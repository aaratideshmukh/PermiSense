"""Honest evaluation.

* Every model is trained on the training split only; the LLM's retrieval
  library is the training split only; scores are on the held-out test split.
* No threshold, training choice or prompt is tuned on the test split.
* Claude is scored on a fixed, stratified sample of test apps, and the other
  models are re-scored on *exactly the same* apps, so the comparison is fair.
* Apps that Claude did not answer are reported, and also counted as mistakes.
* 95% confidence intervals come from bootstrap resampling.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from .data import LABELS, Dataset, load_raw
from .llm import TOKENS, ClaudeAnalyst, LLMResult, build_user_message, cost_of, select_examples
from .models import THRESHOLD, Detector, fit_all, save_model
from .store import NumpyIndex

CHARS_PER_TOKEN = 2.8   # a careful guess: feature names take more tokens than ordinary text
TYPICAL_ANSWER = 800    # tokens, including Claude's thinking at low effort
GIVE_UP_AFTER = 10      # failed questions in a row


def metrics(y_true, y_pred, p_malware=None) -> dict:
    y, hit = np.asarray(y_true).astype(bool), np.asarray(y_pred).astype(bool)
    tp, fp, tn, fn = (int(v.sum()) for v in (y & hit, ~y & hit, ~y & ~hit, y & ~hit))
    out = {
        "n": len(y),
        "accuracy": (tp + tn) / len(y) if len(y) else 0.0,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }
    if p_malware is not None and 0 < y.sum() < len(y):
        out["roc_auc"] = float(roc_auc_score(y, p_malware))
    return out


def with_ci(y_true, y_pred, p=None, n_boot: int = 1000, seed: int = 0) -> dict:
    """Metrics with 95% intervals. Accuracy and F1 depend only on the four counts (hits, false alarms, ...), so
    resampling the apps comes down to drawing new counts."""
    m = metrics(y_true, y_pred, p)
    share = [m["confusion"][k] / m["n"] for k in ("tp", "fp", "fn", "tn")]
    tp, fp, fn, tn = np.random.default_rng(seed).multinomial(m["n"], share, size=n_boot).T
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    m["f1_ci95"] = np.percentile(f1, [2.5, 97.5]).tolist()
    m["accuracy_ci95"] = np.percentile((tp + tn) / m["n"], [2.5, 97.5]).tolist()
    return m


def score_model(model, X, y) -> dict:
    p = model.predict_proba(X)[:, 1]
    return with_ci(y, p >= THRESHOLD, p)


def stratified_sample(y: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    """Indices of a fixed, label-stratified sample (all indices if n >= len(y))."""
    if n >= len(y):
        return np.arange(len(y))
    sample, _ = train_test_split(np.arange(len(y)), train_size=n, stratify=y, random_state=seed)
    return np.sort(sample)


def run_baselines(ds: Dataset, save_to: Path | None = None, k: int = 5) -> dict:
    """Train PermiSense's own model ("detector") and the plain models, and score them on the test split."""
    models = {"detector": Detector.train(ds), **fit_all(ds.train.X, ds.train.y, ds.train.ids, k=k)}
    if save_to is not None:
        save_model(models["detector"], save_to)
    return {"models": models, "test": {name: score_model(m, ds.test.X, ds.test.y) for name, m in models.items()}}


def leakage_check(csv_path: Path, seed: int = 42) -> dict:
    """What a careless random split of the raw rows (duplicates included) would report."""
    df = load_raw(csv_path).dropna()
    y = df["class"].map(LABELS).to_numpy()
    X = df.drop(columns=["class"]).to_numpy(dtype=np.uint8)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.15, stratify=y, random_state=seed)
    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=seed).fit(Xtr, ytr)
    train_keys = {x.tobytes() for x in Xtr}
    seen = np.array([x.tobytes() in train_keys for x in Xte])
    p = rf.predict_proba(Xte)[:, 1]
    return {
        "naive_split_random_forest": metrics(yte, p >= THRESHOLD, p),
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
                try:
                    rec = json.loads(line)
                except ValueError:  # an empty line, or one cut off when the run was interrupted
                    continue
                self.items[rec["key"]] = rec

    def get(self, key: str) -> dict | None:
        return self.items.get(key)

    def add(self, key: str, rec: dict) -> None:
        rec = {"key": key, **rec}
        self.items[key] = rec
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")


@dataclass(eq=False)
class Job:
    """One question for Claude."""

    mode: str
    i: int                # row in the test split
    vector: np.ndarray
    neighbors: list
    key: str              # the same question, model and settings give the same key, so it is never paid for twice
    cost: float | None    # what it will probably cost in USD (without prompt caching); None if the price is unknown
    most: float | None    # the most it can cost: the longest possible answer, twice, because a bad answer is asked again


def make_jobs(ds: Dataset, analyst: ClaudeAnalyst, modes: Sequence[str], idx: np.ndarray, k: int = 5) -> list[Job]:
    index = NumpyIndex(ds.train.ids, ds.train.X, ds.train.y)
    system = {mode: len(analyst.system_for(mode)) for mode in modes}
    jobs = []
    for i in idx:   # app by app, so a run that stops early has still asked every mode about the same apps
        v = ds.test.X[i]
        near = [(n, index.vector(n.id)) for n in index.nearest(v, k) if n.similarity > 0]
        for mode in modes:
            nbrs = near if mode == "rag" else []
            user = build_user_message(analyst.catalog, v, nbrs)
            size, none = (system[mode] + len(user)) / CHARS_PER_TOKEN, dict.fromkeys(TOKENS, 0)
            cost = cost_of(analyst.model, {**none, "input_tokens": size, "output_tokens": TYPICAL_ANSWER})
            most = cost_of(analyst.model, {**none, "cache_creation_input_tokens": size, "output_tokens": analyst.max_tokens})
            jobs.append(Job(mode, int(i), v, nbrs, f"{ds.test.ids[i]}|{analyst.prompt_hash(mode, user)}",
                            cost, None if most is None else 2 * most))
    return jobs


def _ask(analyst: ClaudeAnalyst, todo: list[Job], cache: ResultCache, workers: int, max_usd: float | None,
         progress: Callable[[str], None]) -> tuple[str | None, set[str]]:
    """Ask Claude. Stops early when every further call would fail (bad key, no credit), when nothing works any more,
    and before a call that could pass the spending limit. Returns why it stopped, if it did, and the keys of the
    calls that failed."""
    spent, stopped, failed, done, in_a_row, started = 0.0, None, set(), 0, 0, time.time()
    waiting, running = todo[::-1], {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            while waiting and not stopped and len(running) < workers:
                at_most = spent + sum(j.most or 0 for j in (*running.values(), waiting[-1]))
                if max_usd is not None and at_most > max_usd:
                    if not running:   # otherwise wait: the running ones will probably cost less than their maximum
                        stopped = f"the next question could pass the spending limit of ${max_usd:.2f}"
                    break
                job = waiting.pop()
                running[pool.submit(analyst.analyze, job.vector, mode=job.mode, neighbors=job.neighbors)] = job
            if not running:
                return stopped, failed
            for future in wait(running, return_when=FIRST_COMPLETED).done:
                job, res = running.pop(future), future.result()
                done += 1
                # An unknown price counts as the maximum. A failed call costs nothing or, after a timeout, about the usual.
                spent += (job.most if res.cost_usd is None else res.cost_usd or job.cost) or 0.0
                in_a_row = 0 if res.ok or res.refused else in_a_row + 1
                if not stopped and (res.fatal or in_a_row >= GIVE_UP_AFTER):
                    stopped = res.error if res.fatal else f"{in_a_row} questions in a row failed ({res.error})"
                # Temporary failures (rate limit, no connection) are not kept, so the next run asks again.
                if res.ok or res.refused or (res.error or "").startswith(("invalid JSON", "response cut off", "no usable")):
                    cache.add(job.key, {"mode": job.mode, **res.to_dict()})
                else:
                    failed.add(job.key)
                if done % 25 == 0 or not (waiting or running):
                    progress(f"  {done}/{len(todo)} done, about ${spent:.2f} spent, {time.time() - started:.0f}s")


def run_llm(ds: Dataset, analyst: ClaudeAnalyst, modes: Sequence[str], idx: np.ndarray, cache: ResultCache,
            k: int = 5, workers: int = 4, max_usd: float | None = None,
            progress: Callable[[str], None] = print) -> dict:
    jobs = make_jobs(ds, analyst, modes, idx, k)
    todo = [j for j in jobs if cache.get(j.key) is None]
    if max_usd is not None and any(j.cost is None for j in todo):
        raise ValueError(f"No price is known for {analyst.model}, so the spending limit cannot be kept")
    progress(f"{len(jobs)} questions, {len(jobs) - len(todo)} already answered, {len(todo)} to ask")
    stopped, failed = _ask(analyst, todo, cache, workers, max_usd, progress)
    if stopped:
        progress(f"Stopped early: {stopped}. Run the same command again to continue where it stopped.")

    results = {}
    for mode in modes:
        rows = [(j, cache.get(j.key)) for j in jobs if j.mode == mode]
        kept = [r for _, r in rows if r is not None]
        answers = [(j.i, LLMResult.from_dict(r)) for j, r in rows if r is not None and r["ok"]]
        refused = sum(r["refused"] for r in kept)
        not_asked = sum(r is None and j.key not in failed for j, r in rows)
        where = np.array([i for i, _ in answers], dtype=int)
        says = np.array([r.verdict.verdict == "malware" for _, r in answers], dtype=bool)
        m = {}
        if answers:
            truth = ds.test.y[where] == 1
            m = with_ci(truth, says, np.array([r.verdict.malware_probability for _, r in answers]))
            m["accuracy_if_unanswered_are_wrong"] = float((says == truth).sum() / (len(rows) - not_asked))
            m["contradicts_itself"] = float(np.mean([not r.verdict.consistent for _, r in answers]))
            m["names_missing_features"] = float(np.mean([bool(r.unsupported) for _, r in answers]))
        costs = [r.get("cost_usd") for r in kept]
        results[mode] = {
            "metrics": m,
            "answered": len(answers),
            "refused": refused,
            "failed": len(rows) - len(answers) - refused - not_asked,
            "not_asked": not_asked,
            "answered_indices": where.tolist(),
            "says_malware": says.tolist(),
            "cost_usd": None if None in costs else float(sum(costs)),
            "tokens": {t: int(sum(r["usage"].get(t, 0) for r in kept)) for t in TOKENS},
        }
    return {"stopped": stopped, "modes": results}


def second_opinion(y, model_says, claude_says) -> dict:
    """What Claude adds while the model decides: when the two disagree, a person is asked."""
    y, model_says, claude_says = (np.asarray(a).astype(bool) for a in (y, model_says, claude_says))
    differ, wrong = model_says != claude_says, model_says != y
    return {"apps": len(y), "disagreements": int(differ.sum()), "model_mistakes": int(wrong.sum()),
            "model_mistakes_caught": int((differ & wrong).sum())}


def examples_for(ds: Dataset):
    return select_examples(ds.catalog, ds.train.ids, ds.train.X, ds.train.y)
