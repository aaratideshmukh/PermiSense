from types import SimpleNamespace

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
    ds, a = _analyst(settings, client, model="claude-opus-5-6")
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
    assert not r.ok and r.fatal and "not set up" in r.error


def test_answers_in_a_slightly_different_form_are_accepted():
    from permisense.llm import Verdict

    v = Verdict.model_validate({
        "verdict": "Malware", "malware_probability": 90, "risk_level": "HIGH", "threat_type": "x", "summary": "x",
        "key_indicators": [{"feature": "SEND_SMS", "why": "x", "points_to": "Malware"}],
        "benign_explanations": [], "recommended_action": "x"})
    assert v.verdict == "malware" and v.risk_level == "high" and v.malware_probability == 0.9 and v.consistent


def test_a_bad_answer_is_asked_again_only_once(settings):
    client = FakeClient("garbage")
    ds, a = _analyst(settings, client)
    assert not a.analyze(ds.catalog.vector(["INTERNET"])).ok
    assert len(client.calls) == 2


def test_failed_calls_are_explained():
    import anthropic

    from permisense.llm import _explain

    def failed(kind, status, message="x"):
        return _explain(kind(message, response=SimpleNamespace(status_code=status, headers={}, request=None), body=None))

    text, fatal = failed(anthropic.AuthenticationError, 401)
    assert "did not accept" in text and "ANTHROPIC_API_KEY" in text and fatal
    text, fatal = failed(anthropic.BadRequestError, 400, "Your credit balance is too low")
    assert "no credit left" in text and fatal
    text, fatal = failed(anthropic.InternalServerError, 529)
    assert "Try again" in text and not fatal
    assert not failed(anthropic.RateLimitError, 429)[1]
