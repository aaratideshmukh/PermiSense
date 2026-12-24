"""Puts the pieces together: one call turns a feature vector into a full report.

Report = present features (explained) + similar known apps (retrieval) + the
random forest's verdict + Claude's explanation and second opinion, plus every
reason why a person should take a look.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from . import data as data_mod
from .apk import LAST_API_IN_TRAINING_DATA, ApkResult, explain_match
from .config import Settings
from .features import NEWER_PERMISSIONS, SYSTEM_ONLY, FeatureCatalog
from .llm import LABEL_NAMES, ClaudeAnalyst, select_examples
from .models import FEW_FEATURES, THRESHOLD, Detector, load_or_train
from .store import Store, open_store


@dataclass
class Engine:
    settings: Settings
    catalog: FeatureCatalog
    store: Store
    detector: Detector
    analyst: ClaudeAnalyst | None
    shares: dict[str, tuple[float, float]]   # feature -> share of normal and of malware training apps with it
    trained_on: frozenset[str]               # ids of the training apps
    llm_status: str = "off"                  # "off", "not checked", "ready" or "failed"
    llm_note: str | None = None

    @classmethod
    def from_settings(cls, settings: Settings, client=None, use_llm: bool | None = None) -> "Engine":
        ds = data_mod.load(settings)
        store = open_store(settings.database_url)
        store.init_schema(len(ds.catalog))
        # A library from an older split could contain today's test apps, so it is replaced.
        if store.library_version() != ds.fingerprint or store.library_size() != len(ds.train):
            store.load_library(ds.train.ids, ds.train.X, ds.train.y, "train", version=ds.fingerprint)
        detector = load_or_train(ds, settings.detector_file)

        if use_llm is None:
            use_llm = os.environ.get("PERMISENSE_LLM", "on").lower() not in ("off", "0", "false", "no")
        analyst, status, note = None, "off", "Claude is switched off (PERMISENSE_LLM=off)"
        if use_llm:
            examples = select_examples(ds.catalog, ds.train.ids, ds.train.X, ds.train.y)
            analyst = ClaudeAnalyst(ds.catalog, examples, settings.model, settings.effort, client=client,
                                    timeout=settings.llm_timeout)
            status, note = "not checked", None
        return cls(settings, ds.catalog, store, detector, analyst, ds.feature_shares,
                   frozenset(map(str, ds.train.ids)), status, note)

    def check_claude(self) -> None:
        """Find out whether Claude can be used before anyone needs it. This request is free."""
        if self.analyst is not None:
            problem = self.analyst.check()
            self.llm_status, self.llm_note = ("failed", problem) if problem else ("ready", None)

    def _ask_claude(self, vector: np.ndarray, mode: str, neighbors: Sequence, newer: Sequence[str]) -> dict[str, Any]:
        res = self.analyst.analyze(vector, mode=mode, neighbors=neighbors, newer=newer)
        if res.ok:
            self.llm_status, self.llm_note = "ready", None
        elif res.fatal:
            self.llm_status, self.llm_note = "failed", res.error
        return {"mode": mode, **res.to_dict()}

    def analyze(self, vector: np.ndarray, *, source: str = "features", sample_id: str | None = None,
                sha256: str | None = None, mode: str = "rag", use_llm: bool = True, save: bool = True,
                apk: ApkResult | None = None, true_label: str | None = None) -> dict:
        vector = np.asarray(vector, dtype=np.uint8)
        if vector.shape != (len(self.catalog),):
            raise ValueError(f"expected {len(self.catalog)} features, got shape {vector.shape}")
        present = self.catalog.present(vector)
        newer = list(apk.newer_permissions) if apk else []
        problems = list(apk.problems) if apk else []
        if not present:
            problems.append(f"None of the {len(self.catalog)} features were found, so there is nothing to judge.")

        # Apps with nothing in common say nothing about this one.
        neighbors = [n for n in self.store.nearest(vector, self.settings.neighbors,
                                                   exclude={sample_id} if sample_id else None) if n.similarity > 0]
        row = vector.reshape(1, -1)
        forest_p = float(self.detector.score(row)[0])
        forest_says = "malware" if forest_p >= THRESHOLD else "benign"

        llm_part: dict[str, Any] = {"mode": mode, "ok": False, "verdict": None}
        if self.analyst is None:
            llm_part["error"] = self.llm_note
        elif not use_llm:
            llm_part["error"] = "Claude was not asked"
        elif not present:
            llm_part["error"] = "Claude was not asked: there are no features to show it"
        else:
            known = [(n, self.store.get_sample(n.id)) for n in neighbors]
            llm_part = self._ask_claude(vector, mode, [(n, s["vector"]) for n, s in known if s], newer)
        claude = llm_part["verdict"] if llm_part["ok"] else None

        verdict, prob, decided_by = forest_says, forest_p, "random_forest"
        if claude and self.settings.decider == "claude":
            verdict, prob, decided_by = claude["verdict"], claude["malware_probability"], "claude"
        if not present or (problems and verdict == "benign"):
            verdict, prob = "unknown", None  # finding nothing is not the same as being safe

        disagree = claude is not None and claude["verdict"] != forest_says
        reasons = list(problems)
        if present:
            if disagree:
                reasons.append(f"The model says {forest_says}, but Claude says {claude['verdict']}.")
            if claude and (claude["verdict"] == "malware") != (claude["malware_probability"] >= 0.5):
                reasons.append(f"Claude contradicts itself: it says {claude['verdict']} but gives a "
                               f"{claude['malware_probability']:.0%} chance of malware.")
            if self.detector.too_close(row)[0]:
                reasons.append(f"The model's score ({forest_p:.0%}) is too close to call.")
            if self.detector.looks_padded(row)[0]:
                reasons.append("Without its harmless features this app looks like malware. It may be malware hidden "
                               "inside a normal app.")
            if len(present) <= FEW_FEATURES:
                reasons.append(f"Only {len(present)} feature{'s were' if len(present) > 1 else ' was'} found, which is "
                               "little to go on.")

        notes = []
        if newer:
            (notes if verdict == "malware" else reasons).append(
                "It has powerful newer permissions the model never learned about: "
                f"{', '.join(f'{n} ({NEWER_PERMISSIONS[n]})' for n in newer)}.")
        if sample_id in self.trained_on:
            notes.append("The model was trained on this very app, so a right answer here proves nothing.")
        if apk and apk.target_sdk and apk.target_sdk > LAST_API_IN_TRAINING_DATA:
            notes.append(f"This app is made for a newer Android (API {apk.target_sdk}). The model learned from apps of "
                         "2010-2012, so trust its verdict less.")
        if llm_part.get("unsupported"):
            notes.append("Claude mentioned features this app does not have. Ignore those points: "
                         f"{', '.join(llm_part['unsupported'])}.")

        report = {
            "source": source,
            "sample_id": sample_id,
            "sha256": sha256,
            "package": apk.package if apk else None,
            "verdict": verdict,
            "malware_probability": None if prob is None else round(prob, 4),
            "decided_by": decided_by,
            "needs_review": bool(reasons),
            "review_reasons": reasons,
            "notes": notes,
            "models_disagree": bool(disagree),
            "random_forest": {"malware_probability": round(forest_p, 4)},
            "llm": llm_part,
            "neighbors": [
                {**n.to_dict(), "label_name": LABEL_NAMES[n.label], "similarity": round(n.similarity, 4)}
                for n in neighbors
            ],
            "features": [
                {"name": f.name, "category": f.category, "note": f.note, "system_only": f.name in SYSTEM_ONLY,
                 "in_normal_apps": round(self.shares[f.name][0], 3), "in_malware": round(self.shares[f.name][1], 3),
                 "found_as": explain_match(f.name, apk.features[f.name]) if apk and f.name in apk.features else None}
                for f in present
            ],
        }
        if true_label is not None:
            report["true_label"] = true_label
        if save:
            report["analysis_id"] = self.store.save_analysis(report)
        return report
