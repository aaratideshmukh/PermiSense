import numpy as np
import pytest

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
    assert min(res["random_forest"]["f1"], res["detector"]["f1"]) > res["majority_class"]["f1"]
    low, high = res["detector"]["f1_ci95"]
    assert low < res["detector"]["f1"] < high


def test_llm_eval_caches(settings, tmp_path):
    ds = data.load(settings)
    client = FakeClient()
    a = ClaudeAnalyst(ds.catalog, evaluate.examples_for(ds), "claude-haiku-5-5", client=client)
    cache = evaluate.ResultCache(tmp_path / "c.jsonl")
    idx = evaluate.stratified_sample(ds.test.y, 20)
    r1 = evaluate.run_llm(ds, a, ["zero_shot", "rag"], idx, cache, progress=lambda _m: None)["modes"]
    n_calls = len(client.calls)
    assert n_calls == 40 and r1["rag"]["answered"] == 20
    r2 = evaluate.run_llm(ds, a, ["zero_shot", "rag"], idx, evaluate.ResultCache(tmp_path / "c.jsonl"),
                          progress=lambda _m: None)["modes"]
    assert len(client.calls) == n_calls, "cached results must not be re-requested"
    assert r2["rag"]["metrics"]["f1"] == r1["rag"]["metrics"]["f1"]
    assert r1["rag"]["cost_usd"] > 0


def _run(ds, client, tmp_path, n=20, model="claude-haiku-5-5", **kw):
    a = ClaudeAnalyst(ds.catalog, evaluate.examples_for(ds), model, client=client)
    said = []
    out = evaluate.run_llm(ds, a, ["zero_shot"], evaluate.stratified_sample(ds.test.y, n),
                           evaluate.ResultCache(tmp_path / "x.jsonl"), progress=said.append, **kw)
    return out, said


def test_llm_eval_stops_before_the_spending_limit(settings, tmp_path):
    client = FakeClient()
    out, _ = _run(data.load(settings), client, tmp_path, max_usd=0.011)
    r = out["modes"]["zero_shot"]
    assert "spending limit" in out["stopped"] and 0 < len(client.calls) < 20
    assert r["cost_usd"] <= 0.011 and r["answered"] + r["not_asked"] == 20


def test_the_longest_possible_answers_stay_within_the_limit(settings, tmp_path):
    class Longest(FakeClient):   # every answer is as long as allowed, does not fit the schema, and is asked again
        def __init__(self):
            super().__init__("garbage")
            real = self.messages.create

            def create(**kw):
                r = real(**kw)
                r.usage.output_tokens = kw["max_tokens"]
                return r

            self.messages.create = create

    client = Longest()
    out, _ = _run(data.load(settings), client, tmp_path, max_usd=0.05)
    assert "spending limit" in out["stopped"] and client.calls
    assert out["modes"]["zero_shot"]["cost_usd"] <= 0.05


def test_no_limit_without_a_price(settings, tmp_path):
    with pytest.raises(ValueError, match="No price"):
        _run(data.load(settings), FakeClient(), tmp_path, model="claude-unknown", max_usd=1)


def test_llm_eval_stops_when_every_call_would_fail(settings, tmp_path):
    class NoKey(FakeClient):
        def __init__(self):
            super().__init__()
            self.messages.create = self._fail

        def _fail(self, **kw):
            self.calls.append(kw)
            raise TypeError("Could not resolve authentication method")

    client = NoKey()
    out, _ = _run(data.load(settings), client, tmp_path, workers=2)
    r = out["modes"]["zero_shot"]
    assert "not set up" in out["stopped"] and len(client.calls) <= 4
    assert r["answered"] == 0 and r["failed"] == len(client.calls) and r["not_asked"] == 20 - r["failed"]


def test_refused_apps_are_counted(settings, tmp_path):
    out, _ = _run(data.load(settings), FakeClient("refuse"), tmp_path)
    assert out["modes"]["zero_shot"]["refused"] == 20 and out["modes"]["zero_shot"]["metrics"] == {}


def test_second_opinion():
    got = evaluate.second_opinion([1, 1, 0, 0], [1, 0, 0, 1], [1, 1, 1, 1])
    assert got == {"apps": 4, "disagreements": 2, "model_mistakes": 2, "model_mistakes_caught": 1}


def test_a_cut_off_cache_line_is_skipped(tmp_path):
    cache = evaluate.ResultCache(tmp_path / "c.jsonl")
    cache.add("a", {"ok": True})
    with open(cache.path, "a", encoding="utf-8") as fh:
        fh.write('{"key": "b", "ok": tr')
    assert list(evaluate.ResultCache(cache.path).items) == ["a"]


def test_llm_eval_gives_up_when_nothing_works(settings, tmp_path):
    class Offline(FakeClient):
        def __init__(self):
            super().__init__()
            self.messages.create = self._fail

        def _fail(self, **kw):
            self.calls.append(kw)
            raise ConnectionError("no internet")

    client = Offline()
    out, _ = _run(data.load(settings), client, tmp_path, n=60)
    assert "in a row failed" in out["stopped"] and 10 <= len(client.calls) <= 13


def test_an_unknown_cost_counts_against_the_limit(settings, tmp_path):
    class OtherModel(FakeClient):   # the answer came from a model whose price we do not know
        def __init__(self):
            super().__init__()
            real = self.messages.create

            def create(**kw):
                r = real(**kw)
                r.model = "claude-unknown"
                return r

            self.messages.create = create

    client = OtherModel()
    out, _ = _run(data.load(settings), client, tmp_path, max_usd=0.05)
    assert "spending limit" in out["stopped"] and 0 < len(client.calls) < 20
    assert out["modes"]["zero_shot"]["cost_usd"] is None
