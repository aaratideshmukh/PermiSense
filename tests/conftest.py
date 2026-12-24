"""Shared fixtures: a small synthetic Drebin-style dataset and a fake Claude client."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

FEATURES = [
    ("SEND_SMS", "Manifest Permission"),
    ("READ_PHONE_STATE", "Manifest Permission"),
    ("INTERNET", "Manifest Permission"),
    ("INSTALL_PACKAGES", "Manifest Permission"),
    ("android.intent.action.BOOT_COMPLETED", "Intent"),
    ("android.intent.action.SEND", "API call signature"),
    ("android.intent.action.SENDTO", "Intent"),
    ("bindService", "API call signature"),
    ("transact", "API call signature"),
    ("Ljava.lang.Class.getMethods", "API call signature"),
    ("TelephonyManager.getDeviceId", "API call signature"),
    ("HttpGet.init", "API call signature"),
    ("chmod", "Commands signature"),
    ("/system/bin", "Commands signature"),
]
MAL_BIAS = {"SEND_SMS": 0.8, "READ_PHONE_STATE": 0.8, "android.intent.action.BOOT_COMPLETED": 0.6,
            "chmod": 0.3, "/system/bin": 0.3, "INSTALL_PACKAGES": 0.2, "TelephonyManager.getDeviceId": 0.6}
BEN_BIAS = {"bindService": 0.8, "transact": 0.8, "INTERNET": 0.7, "Ljava.lang.Class.getMethods": 0.5}


def _make_rows(rng, n, malware):
    rows = []
    for _ in range(n):
        bias = MAL_BIAS if malware else BEN_BIAS
        rows.append([int(rng.random() < bias.get(name, 0.1)) for name, _ in FEATURES] + ["S" if malware else "B"])
    return rows


@pytest.fixture(scope="session")
def data_env(tmp_path_factory):
    root = tmp_path_factory.mktemp("permisense")
    raw = root / "data" / "raw"
    raw.mkdir(parents=True)
    rng = np.random.default_rng(1)
    rows = _make_rows(rng, 220, True) + _make_rows(rng, 380, False)
    rows += [list(r) for r in rows[:40]]                       # exact duplicates
    conflict = [1] + [0] * (len(FEATURES) - 1)
    rows += [conflict + ["S"], conflict + ["B"]]                # same vector, both labels
    bad = ["?"] + [0] * (len(FEATURES) - 1) + ["B"]             # missing value
    rows.append(bad)
    header = [n for n, _ in FEATURES] + ["class"]
    lines = [",".join(header)] + [",".join(str(x) for x in r) for r in rows]
    (raw / "drebin-215.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    cats = [f"{n},{c}" for n, c in FEATURES] + ["class,B=Benign; S=Malware"]
    (raw / "feature-categories.csv").write_text("\n".join(cats) + "\n", encoding="utf-8")
    return root


@pytest.fixture(scope="session")
def settings(data_env):
    import os

    os.environ["PERMISENSE_DATA_DIR"] = str(data_env / "data")
    os.environ["PERMISENSE_RESULTS_DIR"] = str(data_env / "results")
    os.environ["DATABASE_URL"] = f"sqlite:///{(data_env / 'data' / 'test.db').as_posix()}"
    os.environ["PERMISENSE_MODEL"] = "claude-haiku-5-5"
    from permisense.config import get_settings
    from permisense.data import prepare

    s = get_settings()
    prepare(s)
    return s


class FakeMessages:
    def __init__(self, parent):
        self.parent = parent

    def create(self, **kwargs):
        self.parent.calls.append(kwargs)
        user = kwargs["messages"][0]["content"]
        review = user.split("App under review:")[-1]
        if self.parent.mode == "refuse":
            return SimpleNamespace(stop_reason="refusal", content=[], usage=None, model=kwargs["model"])
        if self.parent.mode == "garbage":
            text = "not json"
        else:
            bad = "SEND_SMS" in review
            text = json.dumps({
                "verdict": "malware" if bad else "benign",
                "malware_probability": 0.9 if bad else 0.1,
                "risk_level": "high" if bad else "low",
                "threat_type": "SMS fraud" if bad else "none",
                "key_indicators": [{"feature": "SEND_SMS", "why": "sends texts", "points_to": "Malware"}] if bad else [],
                "benign_explanations": [],
                "summary": "fake",
                "recommended_action": "review",
            })
        usage = SimpleNamespace(input_tokens=1000, output_tokens=200, cache_read_input_tokens=0,
                                cache_creation_input_tokens=0)
        return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=text)],
                               usage=usage, model=kwargs["model"])


class FakeClient:
    def __init__(self, mode="ok"):
        self.mode = mode
        self.calls: list[dict] = []
        self.messages = FakeMessages(self)
        self.beta = SimpleNamespace(messages=FakeMessages(self))


@pytest.fixture
def fake_client():
    return FakeClient()
