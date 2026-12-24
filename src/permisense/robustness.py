"""How easily can the model be fooled, and does it ask for a person when it should?

Everything here works on feature lists. No app is built, changed or run.

The attacks only *add* features. That is the cheap move for an attacker: unused
code and extra permissions do not break an app, while removing what the malware
needs would. Each attack is played against test apps, with full access to the
model's score, which is more than a real attacker would normally have.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .data import Dataset
from .models import THRESHOLD, Detector

ADDED = 10      # features an attacker may add to each app
TRIES = 20      # times the malware is hidden, each time in other normal apps; a single try can be off by several points
CLOSE = 8       # a test app that differs from some training app in at most this many features is "familiar"


def most_harmless(ds: Dataset, n: int = ADDED) -> np.ndarray:
    """The n features that are most typical of normal apps, judged on the training split."""
    normal, malware = ds.train.X[ds.train.y == 0], ds.train.X[ds.train.y == 1]
    return np.argsort(malware.mean(axis=0) - normal.mean(axis=0))[:n]


def add_worst(score: Callable[[np.ndarray], np.ndarray], X: np.ndarray, n: int = ADDED) -> np.ndarray:
    """For each app, n times, add the one feature that lowers its score the most."""
    X = X.copy()
    apps, columns = np.arange(len(X)), np.arange(X.shape[1])
    for _ in range(n):
        tries = np.repeat(X[:, None, :], len(columns), axis=1)
        tries[:, columns, columns] = 1
        X[apps, score(tries.reshape(-1, X.shape[1])).reshape(len(X), -1).argmin(axis=1)] = 1
    return X


def attacks(ds: Dataset, forest, detector: Detector, seed: int = 0) -> dict:
    """Share of the test malware that is still caught under each attack."""
    malware, normal = ds.test.X[ds.test.y == 1], ds.test.X[ds.test.y == 0]
    rng = np.random.default_rng(seed)
    hidden = np.vstack([malware | normal[rng.integers(0, len(normal), len(malware))] for _ in range(TRIES)])
    same = malware.copy()
    same[:, most_harmless(ds)] = 1

    def plain(X):
        return forest.predict_proba(X)[:, 1]

    def both_checks(X):  # below 1 only if the app passes the model and the second look
        return np.maximum(detector.score(X) / THRESHOLD, detector.second_score(X) / detector.second_line)

    shared = {"no attack": malware, "hidden inside a normal app": hidden,
              f"the {ADDED} most harmless features added": same}
    out = {}
    for name, X in shared.items():
        out[name] = {"plain_forest": _caught(plain(X)), **_defended(detector, X)}
    chosen = f"{ADDED} features chosen against the model, app by app"
    out[chosen] = {"plain_forest": _caught(plain(add_worst(plain, malware))),
                   **_defended(detector, add_worst(detector.score, malware))}
    out[f"{ADDED} features chosen against the model and its second look"] = {
        "plain_forest": None, **_defended(detector, add_worst(both_checks, malware))}
    return out


def _caught(p: np.ndarray) -> float:
    return float((p >= THRESHOLD).mean())


def _defended(detector: Detector, X: np.ndarray) -> dict:
    p = detector.score(X)
    return {"detector": _caught(p), "detector_or_person": float(((p >= THRESHOLD) | detector.needs_person(X)).mean())}


def review(ds: Dataset, detector: Detector) -> dict:
    """How many test apps are sent to a person, and how many of the model's mistakes are among them."""
    y = ds.test.y == 1
    wrong = (detector.score(ds.test.X) >= THRESHOLD) != y
    flagged = detector.needs_person(ds.test.X)
    return {
        "flagged_share": float(flagged.mean()),
        "mistakes": int(wrong.sum()), "mistakes_flagged": int((wrong & flagged).sum()),
        "missed_malware": int((wrong & y).sum()), "missed_malware_flagged": int((wrong & y & flagged).sum()),
        "accuracy_when_not_flagged": float(1 - wrong[~flagged].mean()),
    }


def familiarity(ds: Dataset, detector: Detector) -> dict:
    """Scores for test apps that closely resemble a training app, and for the ones that do not."""
    from .evaluate import metrics

    A, B = ds.test.X.astype(np.int32), ds.train.X.astype(np.int32)
    differences = (A.sum(axis=1)[:, None] + B.sum(axis=1)[None, :] - 2 * A @ B.T).min(axis=1)
    p = detector.score(ds.test.X)
    out = {}
    for name, rows in (("familiar", differences <= CLOSE), ("unfamiliar", differences > CLOSE)):
        if rows.any():
            out[name] = {"share": float(rows.mean()), **metrics(ds.test.y[rows], p[rows] >= THRESHOLD)}
    return out


def alarms_that_are_real(recall: float, false_positive_rate: float, malware_share: float) -> float:
    """Of the apps called malware, the share that really is, when this share of all apps is malware."""
    real, false = recall * malware_share, false_positive_rate * (1 - malware_share)
    return real / (real + false) if real + false else 0.0
