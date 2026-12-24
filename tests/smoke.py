"""Use a running PermiSense from the outside, the way a person would.

    python tests/smoke.py http://127.0.0.1:5000 [sqlite|postgresql]

Needs only Python itself, so CI can point it at the Docker setup. Claude is never asked.
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request

from apkbuilder import apk   # harmless test APKs, built from scratch


def call(url: str, data: bytes | None = None, **headers) -> tuple[int, dict]:
    request = urllib.request.Request(url, data, {k.replace("_", "-"): v for k, v in headers.items()})
    try:
        with urllib.request.urlopen(request, timeout=90) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def upload(base: str, raw: bytes) -> tuple[int, dict]:
    parts = [b'Content-Disposition: form-data; name="use_llm"\r\n\r\nfalse',
             b'Content-Disposition: form-data; name="file"; filename="demo.apk"\r\n\r\n' + raw]
    body = b"".join(b"--part\r\n" + p + b"\r\n" for p in parts) + b"--part--\r\n"
    return call(f"{base}/api/analyze/apk", body, Content_Type="multipart/form-data; boundary=part")


def check(what: str, ok: bool, got) -> None:
    print(("ok      " if ok else "FAILED  ") + what)
    if not ok:
        sys.exit(f"got: {got}")


def main(base: str, database: str | None = None) -> None:
    base = base.rstrip("/")
    _, h = call(f"{base}/api/health")
    check("it is up, knows the training apps and can read APKs",
          h.get("status") == "ok" and h["library_size"] > 5000 and h["apk_upload"], h)
    if database:
        check(f"it uses {database}", h["database"] == database, h)

    names = ["SEND_SMS", "READ_PHONE_STATE", "android.intent.action.BOOT_COMPLETED"]
    body = json.dumps({"features": names, "use_llm": False}).encode()
    code, r = call(f"{base}/api/analyze", body, Content_Type="application/json")
    check("texts + phone id + start at boot is called malware by the model",
          code == 200 and r["verdict"] == "malware" and r["decided_by"] == "random_forest", r)
    check("it finds similar known apps", len(r["neighbors"]) == 5, r["neighbors"])
    _, saved = call(f"{base}/api/analyses/{r['analysis_id']}")
    check("the report was saved", saved.get("malware_probability") == r["malware_probability"], saved)

    code, r = upload(base, apk(permissions=["android.permission.SEND_SMS"], strings=["chmod 777 /data"], target_sdk=34))
    check("it reads an APK", code == 200 and {f["name"] for f in r["features"]} == {"SEND_SMS", "chmod"}, r)
    code, r = upload(base, b"PK\x03\x04 not really an app")
    check("it refuses a broken APK politely", code == 422 and "error" in r, r)
    code, r = call(f"{base}/api/health", Host="evil.example")
    check("it refuses other websites", code == 403, r)


if __name__ == "__main__":
    main(*sys.argv[1:])
