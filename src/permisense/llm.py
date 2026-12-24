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
from pydantic import BaseModel, ValidationError, field_validator

from .features import COMMAND, INTENT, NEWER_PERMISSIONS, PERMISSION, FeatureCatalog
from .store import Neighbor

MODES = ("zero_shot", "few_shot", "rag")
LABEL_NAMES = {0: "benign", 1: "malware"}

# Models that accept the server-side refusal fallback ("default" routing). Haiku has none.
_FALLBACK_MODELS = {"claude-opus-5-6", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-6", "claude-sonnet-5-5",
                    "claude-fable-5-2", "claude-fable-5-1", "claude-fable-5"}

# USD per million tokens: input, output, cached input. Checked 2026-12-23 at
# https://platform.claude.com/docs/en/about-claude/pricing
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    "claude-sonnet-5-6": (2.00, 10.00, 0.10),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-opus-5-6": (4.00, 20.00, 0.20),
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-opus-4-8": (5.00, 25.00, 0.50),
    "claude-fable-5-2": (8.00, 40.00, 0.20),
}


class Indicator(BaseModel):
    feature: str
    why: str
    points_to: Literal["malware", "benign"]

    # Claude 5.5 and earlier may capitalise enum values differently from the schema.
    _lower = field_validator("points_to", mode="before")(lambda v: v.lower() if isinstance(v, str) else v)


class Verdict(BaseModel):
    verdict: Literal["malware", "benign"]
    malware_probability: float
    risk_level: Literal["low", "medium", "high", "critical"]
    threat_type: str
    key_indicators: list[Indicator]
    benign_explanations: list[str]
    summary: str
    recommended_action: str

    _lower = field_validator("verdict", "risk_level", mode="before")(lambda v: v.lower() if isinstance(v, str) else v)

    @field_validator("malware_probability")
    @classmethod
    def _as_share(cls, p: float) -> float:
        if 1 < p <= 100:  # 90 instead of 0.9
            p /= 100
        return min(1.0, max(0.0, p))

    @property
    def consistent(self) -> bool:
        """Does the probability agree with the verdict?"""
        return (self.verdict == "malware") == (self.malware_probability >= 0.5)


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
            "type": "array",
            "description": "The 2-6 features that most drove the verdict.",
            "items": {
                "type": "object",
                "properties": {
                    "feature": {"type": "string",
                                "description": "Exact name of one feature that the app under review has."},
                    "why": {"type": "string", "description": "A few words on what it shows."},
                    "points_to": {"type": "string", "enum": ["malware", "benign"]},
                },
                "required": ["feature", "why", "points_to"],
                "additionalProperties": False,
            },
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
- Permissions named in its manifest (e.g. SEND_SMS, READ_PHONE_STATE)
- API calls and classes found in its code (e.g. android.telephony.SmsManager, DexClassLoader, Runtime.exec)
- Intents named in its manifest (e.g. android.intent.action.BOOT_COMPLETED)
- Pieces of text in its code that can be shell commands (e.g. chmod, remount, /system/bin)
Features that are not listed are absent. The labelled apps you may be shown date from 2010-2012; the app \
under review can be newer.

How to judge:
- Weigh combinations, not single features. INTERNET or READ_PHONE_STATE alone are common in ordinary apps. \
SMS sending + reading phone identifiers + starting at boot, with little ordinary app structure, is a classic \
premium-SMS fraud pattern.
- Harmless-looking features are weak evidence. Anyone can add unused code to an app, and malware is often \
hidden inside a normal app, so bound services, Binder calls or a rich feature list never cancel out harmful \
features.
- System-level permissions are weak evidence too: in the reference library, READ_LOGS, WRITE_SECURE_SETTINGS \
and STATUS_BAR are about as common in ordinary apps as in malware. INSTALL_PACKAGES is a stronger sign, and so, \
less clearly, is MOUNT_UNMOUNT_FILESYSTEMS.
- `mount` matches any text with those letters, such as "amount" or "mounted", so it means almost nothing on \
its own. chmod, chown, remount and createSubprocess point to rooting.
- Dynamic code loading (DexClassLoader), reflection and crypto are used by both legitimate SDKs and malware \
that hides its payload; treat them as amplifiers, not proof.
- When similar labelled apps are provided, use them as evidence, but check whether the differences matter: \
a near-identical neighbour is strong evidence; a weak or mixed neighbourhood is not.
- Be calibrated: malware_probability should be near 0.5 when the evidence is thin or conflicting, and always \
on the same side of 0.5 as your verdict.
- In key_indicators, copy each feature name exactly from the list of the app under review. Never name a \
feature that is not in that list.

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
    ("dropper", 1, ["INSTALL_PACKAGES"], [], "Asks for the permission to install further apps silently."),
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


def build_user_message(catalog: FeatureCatalog, vector: np.ndarray,
                       neighbors: Sequence[tuple[Neighbor, np.ndarray]] = (), newer: Sequence[str] = ()) -> str:
    """The question for one app. Only names from our own fixed lists go in, never text taken from the
    app itself, so nothing written inside an app can talk to Claude."""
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
    newer = [n for n in newer if n in NEWER_PERMISSIONS]
    if newer:
        parts.append(f"Newer permissions, outside the 215 features ({len(newer)}):")
        parts.extend(f"  - {n}: {NEWER_PERMISSIONS[n]}" for n in newer)
    parts.append("\nGive your verdict.")
    return "\n".join(parts)


@dataclass
class LLMResult:
    ok: bool
    verdict: Verdict | None = None
    error: str | None = None
    refused: bool = False
    fatal: bool = False                                   # every further call would fail too (bad key, no credit)
    unsupported: list[str] = field(default_factory=list)  # features Claude named that the app does not have
    model: str | None = None
    usage: dict = field(default_factory=dict)
    cost_usd: float | None = None

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "verdict": self.verdict.model_dump() if self.verdict else None,
            "error": self.error,
            "refused": self.refused,
            "unsupported": self.unsupported,
            "model": self.model,
            "usage": self.usage,
            "cost_usd": self.cost_usd,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "LLMResult":
        v = Verdict.model_validate(d["verdict"]) if d.get("verdict") else None
        return cls(d["ok"], v, d.get("error"), d.get("refused", False), False, d.get("unsupported") or [],
                   d.get("model"), d.get("usage") or {}, d.get("cost_usd"))


TOKENS = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")


def _tokens(u) -> dict:
    return {k: getattr(u, k, 0) or 0 for k in TOKENS}


def cost_of(model: str, tokens: dict) -> float | None:
    """What one attempt cost in USD, or None if the model's price is not in PRICES."""
    if model not in PRICES:
        return None
    pin, pout, pcached = PRICES[model]
    return (tokens["input_tokens"] * pin + tokens["cache_creation_input_tokens"] * pin * 1.25
            + tokens["cache_read_input_tokens"] * pcached + tokens["output_tokens"] * pout) / 1e6


class ClaudeAnalyst:
    def __init__(self, catalog: FeatureCatalog, examples: Sequence[Example], model: str, effort: str = "low",
                 client=None, max_tokens: int = 8000, timeout: float = 60, max_retries: int = 2):
        self.catalog = catalog
        self.examples = list(examples)
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries
        self._client = client

    @property
    def client(self):
        if self._client is None:
            import anthropic

            # The SDK's own default is to wait up to 10 minutes per attempt.
            self._client = anthropic.Anthropic(timeout=self.timeout, max_retries=self.max_retries)
        return self._client

    def check(self) -> str | None:
        """Is the key valid and does the model exist? Uses no tokens and costs nothing. None means all is well."""
        import anthropic

        try:
            self.client.with_options(timeout=10, max_retries=0).models.retrieve(self.model)
        except anthropic.NotFoundError:
            return f"Claude has no model called {self.model}"
        except Exception as e:
            return _explain(e)[0]
        return None

    def system_for(self, mode: str) -> str:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        return build_system(self.catalog, [] if mode == "zero_shot" else self.examples)

    def prompt_hash(self, mode: str, user: str) -> str:
        h = hashlib.sha256()
        for part in (self.model, self.effort, mode, json.dumps(VERDICT_SCHEMA), self.system_for(mode), user):
            h.update(part.encode("utf-8"))
            h.update(b"\x00")
        return h.hexdigest()[:16]

    def _unsupported(self, verdict: Verdict, vector: np.ndarray, newer: Sequence[str]) -> list[str]:
        out = []
        for i in verdict.key_indicators:
            f = self.catalog.resolve(i.feature)
            has = bool(vector[f.index]) if f else i.feature.rsplit(".", 1)[-1] in newer
            if not has and i.feature not in out:
                out.append(i.feature)
        return out

    def analyze(self, vector: np.ndarray, mode: str = "rag", neighbors: Sequence[tuple[Neighbor, np.ndarray]] = (),
                newer: Sequence[str] = ()) -> LLMResult:
        system = self.system_for(mode)
        user = build_user_message(self.catalog, vector, neighbors if mode == "rag" else (), newer)
        kwargs = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": VERDICT_SCHEMA}},
        )
        usage, cost, served_by, error = dict.fromkeys(TOKENS, 0), 0.0, self.model, None
        for _ in range(2):  # an answer that does not fit the schema is rare, and asking again usually works
            try:
                if self.model in _FALLBACK_MODELS:
                    resp = self.client.beta.messages.create(
                        betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
                else:
                    resp = self.client.messages.create(**kwargs)
            except Exception as e:  # never let an LLM problem break the whole analysis
                error, fatal = _explain(e)
                return LLMResult(False, error=error, fatal=fatal, model=self.model, usage=usage, cost_usd=cost)

            served_by = getattr(resp, "model", None) or self.model
            u = getattr(resp, "usage", None)
            for part in getattr(u, "iterations", None) or [u]:  # with a fallback, each attempt has its own price
                tokens = _tokens(part)
                usage = {k: usage[k] + tokens[k] for k in TOKENS}
                price = cost_of(getattr(part, "model", None) or served_by, tokens)
                cost = None if cost is None or price is None else cost + price
            done = dict(model=served_by, usage=usage, cost_usd=cost)
            if resp.stop_reason == "refusal":
                return LLMResult(False, error="Claude declined to answer", refused=True, **done)
            if resp.stop_reason == "max_tokens":
                return LLMResult(False, error="response cut off (max_tokens)", **done)
            if resp.stop_reason != "end_turn":
                error = f"no usable answer ({resp.stop_reason})"
                continue
            texts = [b.text for b in resp.content if getattr(b, "type", None) == "text"]
            try:
                verdict = Verdict.model_validate_json(texts[-1] if texts else "")
            except ValidationError as e:
                error = f"invalid JSON from Claude: {e.errors()[0]['msg']}"
                continue
            return LLMResult(True, verdict, unsupported=self._unsupported(verdict, vector, newer), **done)
        return LLMResult(False, error=error, model=served_by, usage=usage, cost_usd=cost)


def _explain(e: Exception) -> tuple[str, bool]:
    """A readable message for a failed call, and whether every further call would fail the same way."""
    import anthropic

    how = "Sign in with `ant auth login` or set ANTHROPIC_API_KEY, then restart"
    if isinstance(e, (anthropic.AuthenticationError, anthropic.PermissionDeniedError)):
        return f"Claude did not accept the API key. {how}", True
    if isinstance(e, anthropic.RateLimitError):
        return "Claude's rate limit was reached. Try again in a minute", False
    if isinstance(e, anthropic.APIStatusError):
        if "credit balance" in str(e.message).lower():
            return "The Claude account has no credit left. Add some at platform.claude.com", True
        if e.status_code >= 500:
            return f"Claude is having trouble right now (error {e.status_code}). Try again in a minute", False
        return f"Claude API error {e.status_code}: {str(e.message)[:200]}", isinstance(e, anthropic.NotFoundError)
    if isinstance(e, anthropic.APITimeoutError):
        return "Claude took too long to answer", False
    if isinstance(e, anthropic.APIConnectionError):
        return "Could not reach Claude. Check the internet connection", False
    if "authentication" in str(e).lower() or "credentials" in str(e).lower():
        return f"Claude is not set up. {how}", True
    return f"Claude call failed: {type(e).__name__}: {str(e)[:200]}", False
