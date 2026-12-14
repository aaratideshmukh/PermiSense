"""Classic (non-LLM) classifiers. They are both the baselines the LLM must beat
and the always-available second opinion shown next to Claude's verdict."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from .store import NumpyIndex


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
    joblib.dump(model, path)


def load_model(path: Path):
    return joblib.load(path)
