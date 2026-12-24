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
    assert r["decided_by"] == "random_forest" and r["llm"]["ok"]  # Claude explains, the tested model decides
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


def test_an_app_without_features_is_not_called_safe(client):
    r = client.post("/api/analyze", json={"features": []}).get_json()
    assert r["verdict"] == "unknown" and r["malware_probability"] is None
    assert r["needs_review"] and not r["llm"]["ok"] and r["neighbors"] == []


def test_options_are_read_strictly(client):
    r = client.post("/api/analyze", json={"features": ["android.permission.send_sms"], "use_llm": 0}).get_json()
    assert r["features"][0]["name"] == "SEND_SMS" and not r["llm"]["ok"]
    for bad in ({"features": ["INTERNET"], "use_llm": "maybe"}, {"features": ["INTERNET"], "vector": []}, {"vector": [[1], 2]}):
        assert client.post("/api/analyze", json=bad).status_code == 400
    assert "did you mean SEND_SMS" in client.post("/api/analyze", json={"features": ["SEND_SM"]}).get_json()["error"]
    newer = client.post("/api/analyze", json={"features": ["android.permission.QUERY_ALL_PACKAGES"]})
    assert newer.status_code == 400 and "newer permission" in newer.get_json()["error"]
    for bad in ("limit=x", "seed=x", "label=evil"):
        assert client.get(f"/api/samples?{bad}").status_code == 400
    for missing in ("nothing-here", "analyses/999999", "analyses/99999999999999999999"):
        r = client.get(f"/api/{missing}")
        assert r.status_code == 404 and r.get_json()["error"]


def test_other_websites_cannot_use_the_server(client):
    for host in ("evil.example", "evil.example:5000", "localhost.evil.example", "[broken"):
        assert client.get("/api/health", headers={"Host": host}).status_code in (400, 403)
    for origin in ("http://evil.example", "http://localhost.evil.example", "http://[broken", "null"):
        r = client.post("/api/analyze", json={"features": ["INTERNET"]}, headers={"Origin": origin})
        assert r.status_code == 403
    assert client.post("/api/analyze", json={"features": ["INTERNET"], "use_llm": False},
                       headers={"Origin": "http://localhost"}).status_code == 200
    assert "frame-ancestors 'none'" in client.get("/").headers["Content-Security-Policy"]


def test_saved_reports_keep_the_true_label(client):
    sid = client.get("/api/samples?limit=1").get_json()[0]["id"]
    r = client.post("/api/analyze", json={"sample_id": sid, "use_llm": False}).get_json()
    saved = client.get(f"/api/analyses/{r['analysis_id']}").get_json()
    assert saved["true_label"] == r["true_label"] and saved["analysis_id"] == r["analysis_id"]


def test_apk_upload_end_to_end(client):
    pytest.importorskip("androguard")
    from . import apkbuilder as build

    def upload(raw):
        return client.post("/api/analyze/apk", data={"file": (io.BytesIO(raw), "x.apk"), "use_llm": "0"},
                           content_type="multipart/form-data")

    r = upload(build.apk(permissions=["android.permission.SEND_SMS"], target_sdk=34)).get_json()
    assert r["package"] == "com.example.demo" and [f["name"] for f in r["features"]] == ["SEND_SMS"]
    assert any("newer Android" in n for n in r["notes"])
    hidden = upload(build.apk(permissions=["android.permission.INTERNET"], components=[("activity", ".Gone", None)])).get_json()
    assert hidden["verdict"] in ("unknown", "malware") and any("packed" in x for x in hidden["review_reasons"])
    assert upload(b"PK\x03\x04 broken").status_code == 422
