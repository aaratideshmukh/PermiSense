import io

import pytest

from permisense.app import create_app
from permisense.engine import Engine

from .conftest import FakeClient


@pytest.fixture
def client(settings):
    engine = Engine.from_settings(settings, client=FakeClient())
    app = create_app(settings, engine)
    app.testing = True
    return app.test_client()


def test_health(client):
    h = client.get("/api/health").get_json()
    assert h["status"] == "ok" and h["llm_available"] and h["library_size"] > 0


def test_index_page(client):
    r = client.get("/")
    assert r.status_code == 200 and b"PermiSense" in r.data


def test_samples_never_from_training(client):
    assert client.get("/api/samples?split=train").status_code == 400
    items = client.get("/api/samples?split=test&label=malware&limit=5").get_json()
    assert items and all(i["label"] == "malware" for i in items)


def test_analyze_sample(client):
    sid = client.get("/api/samples?split=test&limit=1").get_json()[0]["id"]
    r = client.post("/api/analyze", json={"sample_id": sid, "mode": "rag"}).get_json()
    assert r["verdict"] in ("malware", "benign")
    assert r["decided_by"] == "claude"
    assert r["true_label"] in ("malware", "benign")
    assert all(n["id"] != sid for n in r["neighbors"])
    assert client.get(f"/api/analyses/{r['analysis_id']}").get_json()["verdict"] == r["verdict"]


def test_analyze_features_and_errors(client):
    r = client.post("/api/analyze", json={"features": ["SEND_SMS", "READ_PHONE_STATE"]})
    assert r.status_code == 200 and r.get_json()["llm"]["verdict"]["verdict"] == "malware"
    assert client.post("/api/analyze", json={"features": ["NOT_A_FEATURE"]}).status_code == 400
    assert client.post("/api/analyze", json={"vector": [1, 0]}).status_code == 400
    assert client.post("/api/analyze", json={"features": ["SEND_SMS"], "mode": "nope"}).status_code == 400
    assert client.post("/api/analyze", data="x").status_code == 400


def test_without_llm_falls_back_to_forest(client):
    r = client.post("/api/analyze", json={"features": ["INTERNET"], "use_llm": False}).get_json()
    assert r["decided_by"] == "random_forest" and r["llm"]["ok"] is False


def test_apk_upload_rejects_non_zip(client):
    r = client.post("/api/analyze/apk", data={"file": (io.BytesIO(b"hello"), "x.apk")},
                    content_type="multipart/form-data")
    assert r.status_code == 400
