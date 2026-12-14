"""Claude-based malware analyst.

Three prompting modes, so the evaluation can show what each part adds:

* ``zero_shot``: instructions + the app's features.
* ``few_shot``: adds a fixed set of labelled example apps (worked examples).
* ``rag``: adds, for each app, the most similar *labelled* apps from the
  reference library (retrieval-augmented generation), with what they share
  and how they differ.

Claude answers in a fixed JSON schema (structured outputs), so every verdict
comes with a probability, indicators, innocent explanations and a summary.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Literal, Sequence

import numpy as np
from pydantic import BaseModel, ValidationError

from .features import COMMAND, INTENT, PERMISSION, FeatureCatalog
from .store import Neighbor

MODES = ("zero_shot", "few_shot", "rag")
LABEL_NAMES = {0: "benign", 1: "malware"}

# Models that accept the server-side refusal fallback ("default" routing).
_FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-1", "claude-fable-5-2"}


class Verdict(BaseModel):
    verdict: Literal["malware", "benign"]
    malware_probability: float
    risk_level: Literal["low", "medium", "high", "critical"]
    threat_type: str
    key_indicators: list[str]
    benign_explanations: list[str]
    summary: str
    recommended_action: str


VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["malware", "benign"]},
        "malware_probability": {
            "type": "number",
            "description": "Your probability (0 to 1) that the app is malware.",
        },
        "risk_level": {"type": "string", "enum": ["low", "medium", "high", "critical"]},
        "threat_type": {
            "type": "string",
            "description": "Most likely malware type (e.g. 'SMS fraud', 'spyware', 'dropper', "
                           "'root exploit', 'adware'), or 'none' if benign.",
        },
        "key_indicators": {
            "type": "array", "items": {"type": "string"},
            "description": "The 2-6 features that most drove the verdict, each with a few words of why.",
        },
        "benign_explanations": {
            "type": "array", "items": {"type": "string"},
            "description": "Innocent reasons an ordinary app could have these features (empty if none).",
        },
        "summary": {"type": "string", "description": "Two or three sentences an analyst can read quickly."},
        "recommended_action": {"type": "string"},
    },
    "required": ["verdict", "malware_probability", "risk_level", "threat_type", "key_indicators",
                 "benign_explanations", "summary", "recommended_action"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """You are PermiSense, an Android malware analyst working for a defensive security team. \
You triage apps from *static* features only: nothing is executed. Your output helps a human analyst \
decide which apps need a closer look.

Each app is described by the subset of 215 Drebin features it has:
- Manifest permissions it requests (e.g. SEND_SMS, READ_PHONE_STATE)
- API calls found in its code (e.g. android.telephony.SmsManager, DexClassLoader, Runtime.exec)
- Intents it listens for (e.g. android.intent.action.BOOT_COMPLETED)
- Shell-command strings in its code (e.g. chmod, remount, /system/bin)
Features that are not listed are absent.

How to judge:
- Weigh combinations, not single features. INTERNET or READ_PHONE_STATE alone are common in ordinary apps. \
SMS sending + reading phone identifiers + starting at boot, with little ordinary app structure, is a classic \
premium-SMS fraud pattern.
- System-only permissions (e.g. INSTALL_PACKAGES, DELETE_PACKAGES, MASTER_CLEAR) cannot be granted to a \
normal app; requesting them is suspicious. Shell commands like chmod/remount/'su' paths point to rooting.
- Dynamic code loading (DexClassLoader), reflection and crypto are used by both legitimate SDKs and malware \
that hides its payload; treat them as amplifiers, not proof.
- Ordinary, well-built apps often use bound services and Binder IPC (bindService, onServiceConnected, \
transact, ServiceConnection); their presence leans benign.
- When similar labelled apps are provided, use them as evidence, but check whether the differences matter: \
a near-identical neighbour is strong evidence; a weak or mixed neighbourhood is not.
- Be calibrated: malware_probability should be near 0.5 when the evidence is thin or conflicting.

Answer only with the JSON object described by the schema."""


def describe_vector(catalog: FeatureCatalog, vector: np.ndarray, notes: bool = True) -> str:
    present = catalog.present(vector)
    if not present:
        return "(no features present)"
    groups: dict[str, list[str]] = {}
    for f in present:
        groups.setdefault(f.category, []).append(f.describe() if notes else f.name)
    order = [PERMISSION, "API call signature", INTENT, COMMAND]
    lines = []
    for cat in order + [c for c in groups if c not in order]:
        if cat in groups:
            lines.append(f"{cat} ({len(groups[cat])}):")
            lines.extend(f"  - {item}" for item in groups[cat])
    return "\n".join(lines)


def feature_names(catalog: FeatureCatalog, vector: np.ndarray) -> list[str]:
    return [f.name for f in catalog.present(vector)]


@dataclass
class Example:
    id: str
    label: int
    vector: np.ndarray
    why: str


# Each rule picks one labelled training app that illustrates a pattern.
_EXAMPLE_RULES: list[tuple[str, int, list[str], list[str], str]] = [
    ("sms_fraud", 1, ["SEND_SMS", "READ_PHONE_STATE", "android.intent.action.BOOT_COMPLETED"],
     ["bindService"], "SMS sending + identifiers + boot persistence, no ordinary service structure."),
    ("rooting", 1, ["chmod"], [], "Shell commands for changing permissions/remounting suggest a root exploit."),
    ("dropper", 1, ["INSTALL_PACKAGES"], [], "Requests a system-only permission to install further apps."),
    ("spyware", 1, ["READ_SMS", "INTERNET"], ["SEND_SMS"], "Reads messages and has network access."),
    ("rich_benign", 0, ["INTERNET", "ACCESS_FINE_LOCATION", "CAMERA", "bindService"], [],
     "Many sensitive permissions, but with normal app structure; permissions alone are not malice."),
    ("messaging_benign", 0, ["SEND_SMS", "bindService"], [],
     "A benign app that legitimately sends SMS; SMS alone is not proof."),
    ("simple_benign", 0, ["INTERNET"], ["SEND_SMS", "READ_SMS"], "A small app with few capabilities."),
    ("crypto_benign", 0, ["Ljavax.crypto.Cipher", "transact"], ["SEND_SMS"],
     "Uses crypto and IPC like many normal apps; crypto alone is not suspicious."),
]


def select_examples(catalog: FeatureCatalog, ids: Sequence[str], X: np.ndarray, y: np.ndarray) -> list[Example]:
    """Deterministically pick one training app per rule (the one with the median feature count)."""
    out: list[Example] = []
    used: set[str] = set()
    counts = X.sum(axis=1)
    for _, label, must, must_not, why in _EXAMPLE_RULES:
        mask = y == label
        for name in must:
            f = catalog.get(name)
            if f is not None:
                mask &= X[:, f.index] == 1
        for name in must_not:
            f = catalog.get(name)
            if f is not None:
                mask &= X[:, f.index] == 0
        cand = [i for i in np.flatnonzero(mask) if str(ids[i]) not in used and counts[i] <= 40]
        if not cand:
            continue
        cand.sort(key=lambda i: (counts[i], str(ids[i])))
        pick = cand[len(cand) // 2]
        used.add(str(ids[pick]))
        out.append(Example(str(ids[pick]), int(label), X[pick], why))
    return out


def build_system(catalog: FeatureCatalog, examples: Sequence[Example]) -> str:
    if not examples:
        return SYSTEM_PROMPT
    parts = [SYSTEM_PROMPT, "\n\nWorked examples (labelled apps from the reference library):"]
    for n, ex in enumerate(examples, 1):
        parts.append(
            f"\n<example index=\"{n}\" label=\"{LABEL_NAMES[ex.label]}\">\n"
            f"{describe_vector(catalog, ex.vector, notes=False)}\n"
            f"Why: {ex.why}\n</example>"
        )
    return "".join(parts)


def build_user_message(catalog: FeatureCatalog, vector: np.ndarray, neighbors: Sequence[tuple[Neighbor, np.ndarray]] = ()) -> str:
    parts = []
    if neighbors:
        mine = set(feature_names(catalog, vector))
        votes = sum(n.label for n, _ in neighbors)
        parts.append(
            f"Most similar labelled apps in the reference library (Jaccard similarity; "
            f"{votes} of {len(neighbors)} are malware):"
        )
        for rank, (n, vec) in enumerate(neighbors, 1):
            theirs = set(feature_names(catalog, vec))
            only_mine = sorted(mine - theirs)
            only_theirs = sorted(theirs - mine)
            parts.append(
                f"<neighbor rank=\"{rank}\" label=\"{LABEL_NAMES[n.label]}\" similarity=\"{n.similarity:.2f}\">\n"
                f"Shared features: {len(mine & theirs)}\n"
                f"Only in the app under review: {', '.join(only_mine) if only_mine else 'none'}\n"
                f"Only in this neighbour: {', '.join(only_theirs) if only_theirs else 'none'}\n"
                f"</neighbor>"
            )
        parts.append("")
    parts.append("App under review:")
    parts.append(describe_vector(catalog, vector, notes=True))
    parts.append("\nGive your verdict.")
    return "\n".join(parts)


@dataclass
class LLMResult:
    ok: bool
    verdict: Verdict | None = None
    error: str | None = None
    refused: bool = False
    model: str | None = None
    usage: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "verdict": self.verdict.model_dump() if self.verdict else None,
            "error": self.error,
            "refused": self.refused,
            "model": self.model,
            "usage": self.usage,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "LLMResult":
        v = Verdict.model_validate(d["verdict"]) if d.get("verdict") else None
        return cls(d["ok"], v, d.get("error"), d.get("refused", False), d.get("model"), d.get("usage", {}))


def _usage(resp) -> dict:
    u = getattr(resp, "usage", None)
    if u is None:
        return {}
    return {
        "input_tokens": getattr(u, "input_tokens", 0) or 0,
        "output_tokens": getattr(u, "output_tokens", 0) or 0,
        "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
        "cache_creation_input_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0,
    }


class ClaudeAnalyst:
    def __init__(self, catalog: FeatureCatalog, examples: Sequence[Example], model: str,
                 effort: str = "low", client=None, max_tokens: int = 8000):
        self.catalog = catalog
        self.examples = list(examples)
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client

    def system_for(self, mode: str) -> str:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        return build_system(self.catalog, [] if mode == "zero_shot" else self.examples)

    def prompt_hash(self, mode: str, user: str) -> str:
        h = hashlib.sha256()
        for part in (self.model, self.effort, mode, self.system_for(mode), user):
            h.update(part.encode("utf-8"))
            h.update(b"\x00")
        return h.hexdigest()[:16]

    def analyze(self, vector: np.ndarray, mode: str = "rag",
                neighbors: Sequence[tuple[Neighbor, np.ndarray]] = ()) -> LLMResult:
        import anthropic

        system = self.system_for(mode)
        user = build_user_message(self.catalog, vector, neighbors if mode == "rag" else ())
        kwargs = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": VERDICT_SCHEMA}},
        )
        try:
            if self.model in _FALLBACK_MODELS:
                resp = self.client.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
            else:
                resp = self.client.messages.create(**kwargs)
        except anthropic.AuthenticationError:
            return LLMResult(False, error="Claude API credentials missing or invalid", model=self.model)
        except anthropic.RateLimitError as e:
            return LLMResult(False, error=f"rate limited: {e}", model=self.model)
        except anthropic.APIStatusError as e:
            return LLMResult(False, error=f"API error {e.status_code}: {e.message}", model=self.model)
        except anthropic.APIConnectionError as e:
            return LLMResult(False, error=f"connection error: {e}", model=self.model)
        except Exception as e:  # never let an LLM problem break the whole analysis
            return LLMResult(False, error=f"Claude call failed: {type(e).__name__}: {e}", model=self.model)

        usage = _usage(resp)
        served_by = getattr(resp, "model", self.model)
        if resp.stop_reason == "refusal":
            return LLMResult(False, error="model declined to answer", refused=True, model=served_by, usage=usage)
        if resp.stop_reason == "max_tokens":
            return LLMResult(False, error="response cut off (max_tokens)", model=served_by, usage=usage)
        text = next((b.text for b in resp.content if getattr(b, "type", None) == "text"), None)
        if text is None:
            return LLMResult(False, error="no text in response", model=served_by, usage=usage)
        try:
            verdict = Verdict.model_validate_json(text)
        except ValidationError as e:
            return LLMResult(False, error=f"invalid JSON from model: {e.errors()[:1]}", model=served_by, usage=usage)
        verdict.malware_probability = float(min(1.0, max(0.0, verdict.malware_probability)))
        return LLMResult(True, verdict, model=served_by, usage=usage)
