"""Honest evaluation.

* Every model is trained on the training split only; the LLM's retrieval
  library is the training split only; scores are on the held-out test split.
* No threshold or prompt is tuned on the test split.
* Claude is scored on a fixed, stratified sample of test apps, and the
  baselines are re-scored on *exactly the same* apps, so the comparison is fair.
* 95% confidence intervals come from bootstrap resampling.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split

from .data import LABELS, Dataset, load_raw
from .llm import ClaudeAnalyst, LLMResult, build_user_message, select_examples
from .models import fit_all, save_model
from .store import NumpyIndex

# USD per million tokens (input, output). Cache reads are billed at ~10% of input.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}


def metrics(y_true, y_pred, p_malware=None) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    out = {
        "n": int(len(y_true)),
        "accuracy": float((tp + tn) / len(y_true)) if len(y_true) else 0.0,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
        "confusion": {"tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)},
    }
    if p_malware is not None and len(set(y_true.tolist())) == 2:
        out["roc_auc"] = float(roc_auc_score(y_true, p_malware))
    return out


def bootstrap_ci(y_true, y_pred, stat: Callable, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        vals.append(stat(y_true[idx], y_pred[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def _f1(t, p):
    return metrics(t, p)["f1"]


def _acc(t, p):
    return float((t == p).mean())


def with_ci(y_true, y_pred, p=None) -> dict:
    m = metrics(y_true, y_pred, p)
    m["f1_ci95"] = bootstrap_ci(y_true, y_pred, _f1)
    m["accuracy_ci95"] = bootstrap_ci(y_true, y_pred, _acc)
    return m


def stratified_sample(y: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """Indices of a fixed, label-stratified sample (all indices if n >= len(y))."""
    if n >= len(y):
        return np.arange(len(y))
    idx = np.arange(len(y))
    sample, _ = train_test_split(idx, train_size=n, stratify=y, random_state=seed)
    return np.sort(sample)


def run_baselines(ds: Dataset, models_dir: Path | None = None, k: int = 5) -> dict:
    models = fit_all(ds.train.X, ds.train.y, ds.train.ids, k=k)
    if models_dir is not None:
        save_model(models["random_forest"], models_dir / "random_forest.joblib")
    out = {}
    for name, m in models.items():
        p = m.predict_proba(ds.test.X)[:, 1]
        pred = (p >= 0.5).astype(int)
        out[name] = with_ci(ds.test.y, pred, p)
    return {"models": models, "test": out}


def leakage_check(csv_path: Path, seed: int = 42) -> dict:
    """What a careless random split of the raw rows (duplicates included) would report."""
    df = load_raw(csv_path).dropna()
    y = df["class"].map(LABELS).to_numpy()
    X = df.drop(columns=["class"]).to_numpy(dtype=np.uint8)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.15, stratify=y, random_state=seed)
    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=seed).fit(Xtr, ytr)
    train_keys = {x.tobytes() for x in Xtr}
    seen = np.array([x.tobytes() in train_keys for x in Xte])
    return {
        "naive_split_random_forest": metrics(yte, rf.predict(Xte), rf.predict_proba(Xte)[:, 1]),
        "naive_test_rows_with_exact_copy_in_train": float(seen.mean()),
    }


# ---------------------------------------------------------------- LLM evaluation

class ResultCache:
    """Append-only JSONL cache so an interrupted or repeated run never pays twice."""

    def __init__(self, path: Path):
        self.path = path
        self.items: dict[str, dict] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.items[rec["key"]] = rec

    def get(self, key: str) -> dict | None:
        return self.items.get(key)

    def add(self, key: str, rec: dict) -> None:
        rec = {"key": key, **rec}
        self.items[key] = rec
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")


def estimate_cost(model: str, n_calls: int, in_tokens: int = 2500, out_tokens: int = 700) -> float | None:
    if model not in PRICES:
        return None
    pin, pout = PRICES[model]
    return n_calls * (in_tokens * pin + out_tokens * pout) / 1e6


def actual_cost(model: str, usages: Sequence[dict]) -> float | None:
    if model not in PRICES:
        return None
    pin, pout = PRICES[model]
    total = 0.0
    for u in usages:
        total += u.get("input_tokens", 0) * pin
        total += u.get("cache_creation_input_tokens", 0) * pin * 1.25
        total += u.get("cache_read_input_tokens", 0) * pin * 0.10
        total += u.get("output_tokens", 0) * pout
    return total / 1e6


def run_llm(ds: Dataset, analyst: ClaudeAnalyst, modes: Sequence[str], idx: np.ndarray, cache: ResultCache,
            k: int = 5, workers: int = 4, progress: Callable[[str], None] = print) -> dict:
    index = NumpyIndex(ds.train.ids, ds.train.X, ds.train.y)
    test = ds.test
    jobs = []
    for mode in modes:
        for i in idx:
            v = test.X[i]
            nbrs = [(n, index.vector(n.id)) for n in index.nearest(v, k)] if mode == "rag" else []
            user = build_user_message(analyst.catalog, v, nbrs)
            key = f"{test.ids[i]}|{analyst.prompt_hash(mode, user)}"
            jobs.append((mode, int(i), v, nbrs, key))

    todo = [j for j in jobs if cache.get(j[4]) is None]
    progress(f"{len(jobs)} calls needed, {len(jobs) - len(todo)} already cached, {len(todo)} to run")

    def call(job):
        mode, i, v, nbrs, key = job
        res = analyst.analyze(v, mode=mode, neighbors=nbrs)
        return job, res

    done = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(call, j) for j in todo]
        for fut in as_completed(futures):
            (mode, i, _v, _n, key), res = fut.result()
            # Do not cache transient failures (rate limits, connection errors) so a re-run retries them.
            if res.ok or res.refused or (res.error or "").startswith(("invalid JSON", "response cut off")):
                cache.add(key, {"mode": mode, "sample_id": str(test.ids[i]), **res.to_dict()})
            done += 1
            if done % 25 == 0 or done == len(todo):
                progress(f"  {done}/{len(todo)} done ({time.time() - t0:.0f}s)")

    results: dict = {}
    for mode in modes:
        rows = [(i, cache.get(key)) for m, i, _v, _n, key in jobs if m == mode]
        answered = [(i, LLMResult.from_dict(r)) for i, r in rows if r is not None and r["ok"]]
        refused = sum(1 for _, r in rows if r is not None and r.get("refused"))
        failed = len(rows) - len(answered) - refused
        if answered:
            ii = np.array([i for i, _ in answered])
            p = np.array([r.verdict.malware_probability for _, r in answered])
            pred = np.array([1 if r.verdict.verdict == "malware" else 0 for _, r in answered])
            m = with_ci(test.y[ii], pred, p)
            # Is Claude's stated probability consistent with its own verdict?
            m["verdict_probability_agreement"] = float(((p >= 0.5).astype(int) == pred).mean())
        else:
            ii, m = np.array([], dtype=int), {}
        usages = [r["usage"] for _, r in rows if r is not None and r.get("usage")]
        results[mode] = {
            "metrics": m,
            "answered": len(answered),
            "refused": refused,
            "failed": failed,
            "coverage": len(answered) / len(rows) if rows else 0.0,
            "answered_indices": ii.tolist(),
            "cost_usd": actual_cost(analyst.model, usages),
            "tokens": {k2: int(sum(u.get(k2, 0) for u in usages)) for k2 in
                       ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")},
        }
    return results


def baselines_on_subset(models: dict, ds: Dataset, idx: np.ndarray) -> dict:
    out = {}
    X, y = ds.test.X[idx], ds.test.y[idx]
    for name, m in models.items():
        p = m.predict_proba(X)[:, 1]
        out[name] = with_ci(y, (p >= 0.5).astype(int), p)
    return out


def examples_for(ds: Dataset):
    return select_examples(ds.catalog, ds.train.ids, ds.train.X, ds.train.y)
