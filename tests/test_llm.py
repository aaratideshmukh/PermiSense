import numpy as np

from permisense import data
from permisense.llm import ClaudeAnalyst, build_system, build_user_message, select_examples
from permisense.store import Neighbor

from .conftest import FakeClient


def _analyst(settings, client, model="claude-haiku-5-5"):
    ds = data.load(settings)
    ex = select_examples(ds.catalog, ds.train.ids, ds.train.X, ds.train.y)
    return ds, ClaudeAnalyst(ds.catalog, ex, model, client=client)


def test_examples_are_from_training_and_mixed(settings):
    ds = data.load(settings)
    ex = select_examples(ds.catalog, ds.train.ids, ds.train.X, ds.train.y)
    assert ex, "expected at least one example"
    assert {e.id for e in ex} <= set(ds.train.ids)
    assert {e.label for e in ex} == {0, 1}
    assert "<example" in build_system(ds.catalog, ex)


def test_user_message_with_neighbors(settings):
    ds = data.load(settings)
    v = ds.catalog.vector(["SEND_SMS", "INTERNET"])
    nv = ds.catalog.vector(["SEND_SMS", "chmod"])
    msg = build_user_message(ds.catalog, v, [(Neighbor("x", 1, 0.33), nv)])
    assert "1 of 1 are malware" in msg
    assert "Only in the app under review: INTERNET" in msg
    assert "Only in this neighbour: chmod" in msg
    assert msg.index("App under review") > msg.index("neighbor")


def test_parses_structured_verdict(settings):
    client = FakeClient()
    ds, a = _analyst(settings, client)
    res = a.analyze(ds.catalog.vector(["SEND_SMS"]), mode="few_shot")
    assert res.ok and res.verdict.verdict == "malware" and res.verdict.malware_probability == 0.9
    call = client.calls[-1]
    assert call["output_config"]["format"]["type"] == "json_schema"
    assert call["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "fallbacks" not in call  # Haiku has no server-side fallback


def test_opus_uses_refusal_fallback(settings):
    client = FakeClient()
    ds, a = _analyst(settings, client, model="claude-opus-5-5")
    a.analyze(ds.catalog.vector(["INTERNET"]), mode="zero_shot")
    assert client.calls[-1]["fallbacks"] == "default"


def test_zero_shot_has_no_examples(settings):
    client = FakeClient()
    ds, a = _analyst(settings, client)
    assert "<example" not in a.system_for("zero_shot")
    assert "<example" in a.system_for("few_shot")


def test_refusal_and_bad_json_are_reported(settings):
    ds, a = _analyst(settings, FakeClient("refuse"))
    r = a.analyze(np.zeros(len(ds.catalog), dtype=np.uint8))
    assert not r.ok and r.refused
    ds, a = _analyst(settings, FakeClient("garbage"))
    r = a.analyze(np.zeros(len(ds.catalog), dtype=np.uint8))
    assert not r.ok and "invalid JSON" in r.error


def test_unexpected_client_error_is_contained(settings):
    class Boom(FakeClient):
        def __init__(self):
            super().__init__()
            self.messages.create = self._boom

        def _boom(self, **kw):
            raise TypeError("Could not resolve authentication method")

    ds, a = _analyst(settings, Boom())
    r = a.analyze(np.zeros(len(ds.catalog), dtype=np.uint8), mode="zero_shot")
    assert not r.ok and "TypeError" in r.error
