"""The models that need no LLM.

``Detector`` is the one PermiSense uses for its verdicts. It is a random forest
trained to be hard to fool, plus a "second look" that asks for a human when an
app seems to have been padded with harmless code.

The others (``make_baselines``) are plain models for comparison: Claude and the
detector both have to be worth it next to them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from .data import Dataset
from .store import NumpyIndex

# Change this when the way the detector is trained changes, so old saved models are not reused.
RECIPE = "hidden-copies-1"
THRESHOLD = 0.5
FEW_FEATURES = 5          # apps with this few features are misjudged about four times as often as the rest

SECOND_LOOK_RATE = 0.02   # share of normal validation apps the second look may flag
REVIEW_RATE = 0.08        # share of validation apps that may count as "too close to call"


def hide_in_normal_apps(malware: np.ndarray, normal: np.ndarray, rng: np.random.Generator,
                        partial: int = 4, full: int = 2) -> np.ndarray:
    """Copies of each malware app wrapped in a randomly chosen normal app.

    A copy keeps every feature of the malware and gains some (``partial``) or all
    (``full``) features of the normal app. Repackaging a popular app with a payload
    is a common way to make Android malware, and these copies teach the forest that
    harmless features do not cancel out harmful ones.
    """
    out = []
    for n in range(partial + full):
        host = normal[rng.integers(0, len(normal), len(malware))]
        if n < partial:
            keep = rng.random(host.shape) < rng.random((len(host), 1))
            host = host & keep.astype(np.uint8)
        out.append(malware | host)
    return np.vstack(out)


def _proba(forest: RandomForestClassifier, X) -> np.ndarray:
    X = np.asarray(X)
    forest.n_jobs = -1 if len(X) >= 200 else 1  # starting worker threads costs more than scoring a few apps
    return forest.predict_proba(X)


@dataclass
class Detector:
    forest: RandomForestClassifier    # sees every feature; gives the verdict
    second: RandomForestClassifier    # sees only the suspicious features
    suspicious: np.ndarray            # columns that are more common in malware than in normal apps
    second_line: float                # the second look asks for a human above this score
    low: float                        # scores from low to high are too close to call
    high: float
    fingerprint: str                  # which split it was trained on
    recipe: str = RECIPE
    sklearn_version: str = sklearn.__version__

    @classmethod
    def train(cls, ds: Dataset, seed: int = 42, trees: int = 300) -> "Detector":
        X, y = ds.train.X, ds.train.y
        malware, normal = X[y == 1], X[y == 0]
        copies = hide_in_normal_apps(malware, normal, np.random.default_rng(seed))
        # All hidden copies of an app together count as much as the app itself.
        weight = np.concatenate([np.ones(len(X)), np.full(len(copies), len(malware) / len(copies))])
        forest = RandomForestClassifier(trees, n_jobs=-1, random_state=seed)
        forest.fit(np.vstack([X, copies]), np.concatenate([y, np.ones(len(copies), dtype=y.dtype)]), sample_weight=weight)

        # Padding an app with harmless-looking features cannot change this score: it never sees them.
        suspicious = np.flatnonzero(malware.mean(axis=0) > normal.mean(axis=0))
        second = RandomForestClassifier(trees, class_weight="balanced", n_jobs=-1, random_state=seed)
        second.fit(X[:, suspicious], y)

        # The lines are drawn on the validation split; the test split is never used here.
        p = forest.predict_proba(ds.val.X)[:, 1]
        calm = ds.val.X[(ds.val.y == 0) & (p < THRESHOLD)]
        line = float(np.quantile(second.predict_proba(calm[:, suspicious])[:, 1], 1 - SECOND_LOOK_RATE)) if len(calm) else 1.0
        margin = min(float(np.quantile(np.abs(p - THRESHOLD), REVIEW_RATE)), 0.4)
        return cls(forest, second, suspicious, line, THRESHOLD - margin, THRESHOLD + margin, ds.fingerprint)

    def predict_proba(self, X) -> np.ndarray:
        return _proba(self.forest, X)

    def score(self, X) -> np.ndarray:
        """Malware probability of each app (one row per app)."""
        return _proba(self.forest, X)[:, 1]

    def second_score(self, X) -> np.ndarray:
        """The same question, asked while covering up everything harmless-looking."""
        return _proba(self.second, np.asarray(X)[:, self.suspicious])[:, 1]

    def looks_padded(self, X) -> np.ndarray:
        """Called benign, but what is left without the harmless features looks like malware."""
        return (self.score(X) < THRESHOLD) & (self.second_score(X) > self.second_line)

    def too_close(self, X) -> np.ndarray:
        p = self.score(X)
        return (p >= self.low) & (p <= self.high)

    def needs_person(self, X) -> np.ndarray:
        """Would the report ask a person to check this app, whatever Claude says?"""
        return self.too_close(X) | self.looks_padded(X) | (np.asarray(X).sum(axis=1) <= FEW_FEATURES)

    def fits(self, ds: Dataset) -> bool:
        """True if this saved model was trained on this split, by this code, with this scikit-learn."""
        return (self.fingerprint, self.recipe, self.sklearn_version) == (ds.fingerprint, RECIPE, sklearn.__version__)


def load_or_train(ds: Dataset, path: Path) -> Detector:
    """The saved detector if it still matches the data; otherwise train a new one and save it."""
    if path.exists():
        try:
            saved = joblib.load(path)
            if isinstance(saved, Detector) and saved.fits(ds):
                return saved
        except Exception:  # damaged file, or saved by an incompatible version: just train again
            pass
    det = Detector.train(ds)
    save_model(det, path)
    return det


class KNNVote:
    """Label = similarity-weighted vote of the k most similar training apps (Jaccard).

    This is exactly the retrieval step the RAG prompt uses, *without* the LLM, so
    comparing it with the RAG mode shows what Claude adds on top of retrieval.
    """

    def __init__(self, k: int = 5):
        self.k = k
        self.index: NumpyIndex | None = None

    def fit(self, X, y, ids=None):
        ids = ids if ids is not None else [str(i) for i in range(len(y))]
        self.index = NumpyIndex(ids, X, y)
        return self

    def predict_proba(self, X) -> np.ndarray:
        assert self.index is not None, "call fit() first"
        p = np.empty(len(X))
        for i, v in enumerate(np.asarray(X)):
            nbrs = self.index.nearest(v, self.k)
            w = np.array([max(n.similarity, 1e-6) for n in nbrs])
            lab = np.array([n.label for n in nbrs])
            p[i] = float((w * lab).sum() / w.sum()) if len(nbrs) else 0.5
        return np.column_stack([1 - p, p])

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def make_baselines(seed: int = 42, k: int = 5) -> dict:
    return {
        "majority_class": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=1, class_weight="balanced", n_jobs=-1, random_state=seed
        ),
        f"knn_vote_k{k}": KNNVote(k=k),
    }


def fit_all(X, y, ids=None, seed: int = 42, k: int = 5) -> dict:
    models = make_baselines(seed, k)
    for name, m in models.items():
        if isinstance(m, KNNVote):
            m.fit(X, y, ids)
        else:
            m.fit(X, y)
    return models


def save_model(model, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    joblib.dump(model, tmp, compress=3)
    tmp.replace(path)  # never leave a half-written model behind
