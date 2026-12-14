import numpy as np

from permisense import data, evaluate
from permisense.llm import ClaudeAnalyst

from .conftest import FakeClient


def test_metrics():
    m = evaluate.metrics([1, 1, 0, 0], [1, 0, 0, 1], [0.9, 0.4, 0.1, 0.6])
    assert m["confusion"] == {"tp": 1, "fp": 1, "tn": 1, "fn": 1}
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["accuracy"] == 0.5
    assert m["roc_auc"] == 0.75


def test_stratified_sample_is_fixed():
    y = np.array([0] * 80 + [1] * 20)
    a = evaluate.stratified_sample(y, 50, seed=0)
    assert np.array_equal(a, evaluate.stratified_sample(y, 50, seed=0))
    assert y[a].sum() == 10
    assert len(evaluate.stratified_sample(y, 1000)) == 100


def test_baselines_beat_majority(settings):
    res = evaluate.run_baselines(data.load(settings))["test"]
    assert res["random_forest"]["f1"] > res["majority_class"]["f1"]


def test_llm_eval_caches(settings, tmp_path):
    ds = data.load(settings)
    client = FakeClient()
    a = ClaudeAnalyst(ds.catalog, evaluate.examples_for(ds), "claude-haiku-5-5", client=client)
    cache = evaluate.ResultCache(tmp_path / "c.jsonl")
    idx = evaluate.stratified_sample(ds.test.y, 20)
    r1 = evaluate.run_llm(ds, a, ["zero_shot", "rag"], idx, cache, progress=lambda _m: None)
    n_calls = len(client.calls)
    assert n_calls == 40 and r1["rag"]["answered"] == 20
    r2 = evaluate.run_llm(ds, a, ["zero_shot", "rag"], idx, evaluate.ResultCache(tmp_path / "c.jsonl"),
                          progress=lambda _m: None)
    assert len(client.calls) == n_calls, "cached results must not be re-requested"
    assert r2["rag"]["metrics"]["f1"] == r1["rag"]["metrics"]["f1"]
    assert r1["rag"]["cost_usd"] > 0
