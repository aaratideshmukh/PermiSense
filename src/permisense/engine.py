"""Puts the pieces together: one call turns a feature vector into a full report.

Report = present features (explained) + similar known apps (retrieval) +
random-forest score + Claude's verdict, plus a flag when the two disagree.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import data as data_mod
from .config import Settings
from .features import SYSTEM_ONLY, FeatureCatalog
from .llm import LABEL_NAMES, ClaudeAnalyst, select_examples
from .models import load_model, save_model
from .store import Store, open_store


@dataclass
class Engine:
    settings: Settings
    catalog: FeatureCatalog
    store: Store
    forest: Any
    analyst: ClaudeAnalyst | None
    llm_unavailable_reason: str | None = None

    @classmethod
    def from_settings(cls, settings: Settings, client=None, use_llm: bool | None = None) -> "Engine":
        ds = data_mod.load(settings)
        store = open_store(settings.database_url)
        store.init_schema(len(ds.catalog))
        if store.library_size() == 0:
            store.load_library(ds.train.ids, ds.train.X, ds.train.y, "train")

        model_path = settings.processed_dir / "models" / "random_forest.joblib"
        if model_path.exists():
            forest = load_model(model_path)
        else:
            from sklearn.ensemble import RandomForestClassifier

            forest = RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=42)
            forest.fit(ds.train.X, ds.train.y)
            save_model(forest, model_path)

        if use_llm is None:
            use_llm = os.environ.get("PERMISENSE_LLM", "on").lower() not in ("off", "0", "false")
        analyst, reason = None, None
        if use_llm:
            try:
                examples = select_examples(ds.catalog, ds.train.ids, ds.train.X, ds.train.y)
                analyst = ClaudeAnalyst(ds.catalog, examples, settings.model, settings.effort, client=client)
            except Exception as e:  # missing credentials or SDK problem: run without the LLM
                reason = f"Claude unavailable: {e}"
        else:
            reason = "Claude disabled (PERMISENSE_LLM=off)"
        return cls(settings, ds.catalog, store, forest, analyst, reason)

    def analyze(self, vector: np.ndarray, *, source: str = "features", sample_id: str | None = None,
                sha256: str | None = None, mode: str = "rag", use_llm: bool = True, save: bool = True) -> dict:
        vector = np.asarray(vector, dtype=np.uint8)
        if vector.shape != (len(self.catalog),):
            raise ValueError(f"expected {len(self.catalog)} features, got shape {vector.shape}")

        k = self.settings.neighbors
        exclude = {sample_id} if sample_id else None
        neighbors = self.store.nearest(vector, k, exclude=exclude)
        nbr_vectors = []
        for n in neighbors:
            s = self.store.get_sample(n.id)
            nbr_vectors.append((n, s["vector"] if s else np.zeros(len(self.catalog), dtype=np.uint8)))

        rf_p = float(self.forest.predict_proba(vector.reshape(1, -1))[0, 1])
        present = self.catalog.present(vector)

        llm_part: dict[str, Any]
        if use_llm and self.analyst is not None:
            res = self.analyst.analyze(vector, mode=mode, neighbors=nbr_vectors)
            llm_part = {"mode": mode, **res.to_dict()}
            if not res.ok and res.error and ("authentication" in res.error.lower() or "credentials" in res.error.lower()):
                # No usable sign-in: stop trying on every request and say so in /api/health.
                self.analyst = None
                self.llm_unavailable_reason = (
                    "Claude is not set up: set ANTHROPIC_API_KEY (or sign in with `ant auth login`) and restart")
                llm_part["error"] = self.llm_unavailable_reason
        else:
            llm_part = {"mode": mode, "ok": False, "verdict": None,
                        "error": self.llm_unavailable_reason or "LLM not requested"}

        if llm_part["ok"]:
            v = llm_part["verdict"]
            verdict, prob, decided_by = v["verdict"], v["malware_probability"], "claude"
            disagree = (rf_p >= 0.5) != (verdict == "malware")
        else:
            verdict, prob, decided_by = ("malware" if rf_p >= 0.5 else "benign"), rf_p, "random_forest"
            disagree = False

        report = {
            "source": source,
            "sample_id": sample_id,
            "sha256": sha256,
            "verdict": verdict,
            "malware_probability": round(prob, 4),
            "decided_by": decided_by,
            "needs_review": bool(disagree or 0.35 <= prob <= 0.65),
            "models_disagree": bool(disagree),
            "random_forest": {"malware_probability": round(rf_p, 4)},
            "llm": llm_part,
            "neighbors": [
                {**n.to_dict(), "label_name": LABEL_NAMES[n.label], "similarity": round(n.similarity, 4)}
                for n in neighbors
            ],
            "features": [
                {"name": f.name, "category": f.category, "note": f.note, "system_only": f.name in SYSTEM_ONLY}
                for f in present
            ],
        }
        if save:
            report["analysis_id"] = self.store.save_analysis(report)
        return report
