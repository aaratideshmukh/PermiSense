import pytest

from permisense import apk, data
from permisense.features import API, Feature, FeatureCatalog

from . import apkbuilder as build


def test_features_follow_the_rules_of_the_dataset(settings):
    cat = data.load(settings).catalog

    def manifest(xml):
        return set(apk.match_manifest(cat, xml))

    def code(strings=(), methods=()):
        return set(apk.match_code(cat, list(strings), methods))

    # Intents count in the manifest only, and part of a longer name counts too.
    assert manifest('<a n="android.intent.action.SENDTO"/>') == {"android.intent.action.SENDTO", "android.intent.action.SEND"}
    assert code(["android.intent.action.BOOT_COMPLETED", "SEND_SMS"]) == set()
    # Permissions count anywhere in the manifest, also on a component. Newer names are not mistaken for older ones.
    assert manifest('<service p="android.permission.SEND_SMS"/>') == {"SEND_SMS"}
    assert manifest('<uses-permission n="android.permission.REQUEST_INSTALL_PACKAGES"/>') == set()
    # Method names count as whole words, commands as pieces of text.
    assert code(["transaction", "su; chmod 777"]) == {"chmod"}
    assert code(["bindService"], [("Lorg/apache/http/client/methods/HttpGet;", "<init>"), ("Ljava/lang/Class;", "getMethods"),
                                  ("Landroid/telephony/TelephonyManager;", "getDeviceId")]) == {
        "bindService", "HttpGet.init", "Ljava.lang.Class.getMethods", "TelephonyManager.getDeviceId"}


def test_class_names():
    names = ["Context.bindService", "bindService", "Binder", "KeySpec", "android.os.IBinder", "Ljavax.crypto.Cipher"]
    cat = FeatureCatalog([Feature(i, n, API) for i, n in enumerate(names)])
    # A call to bindService is not the literal text "Context.bindService".
    assert set(apk.match_code(cat, ["bindService"], [("Landroid/content/Context;", "bindService")])) == {"bindService"}
    # A class counts wherever it is mentioned, and a bare class name also as part of a longer one.
    assert set(apk.match_code(cat, ["Landroid/os/IBinder;", "[Ljavax/crypto/Cipher;", "Ljavax/crypto/spec/SecretKeySpec;"], [])) == {
        "Binder", "KeySpec", "android.os.IBinder", "Ljavax.crypto.Cipher"}


def test_the_clearest_match_is_kept_across_code_files(settings):
    cat = data.load(settings).catalog
    first = apk.match_code(cat, ["prechmodded"], [])
    second = apk.match_code(cat, ["x" * 500 + " chmod 777 " + "y" * 500], [], first)
    assert first == {"chmod": "prechmodded"} and "chmod 777" in second["chmod"] and len(second["chmod"]) < 120
    assert apk.match_code(cat, ["prechmodded"], [], second) == second


def test_the_report_says_when_a_match_is_weak():
    assert apk.explain_match("SEND_SMS", "android.permission.SEND_SMS") is None
    assert "no such power" in apk.explain_match("SEND_SMS", "com.shop.permission.SEND_SMS")
    assert "only as part of" in apk.explain_match("mount", "Total amount")


def _read(settings, tmp_path, raw, **limits):
    pytest.importorskip("androguard")
    (tmp_path / "x.apk").write_bytes(raw)
    return apk.read_apk(settings.catalog_json, tmp_path / "x.apk", **limits)


def test_reads_a_real_file(settings, tmp_path):
    got = _read(settings, tmp_path, build.apk(
        calls=[("Landroid/telephony/TelephonyManager;", "getDeviceId")], strings=["/system/bin/su"], target_sdk=34,
        permissions=["android.permission.SEND_SMS", "android.permission.REQUEST_INSTALL_PACKAGES"]))
    assert set(got.features) == {"SEND_SMS", "TelephonyManager.getDeviceId", "/system/bin"}
    assert got.newer_permissions == ["REQUEST_INSTALL_PACKAGES"] and got.target_sdk == 34 and got.problems == []


def test_hidden_or_missing_code_is_a_problem(settings, tmp_path):
    packed = build.apk(components=[("activity", ".A", None), ("service", ".B", None)])
    assert "packed" in _read(settings, tmp_path, packed).problems[0]
    assert "no code" in _read(settings, tmp_path, build.zip_of({"AndroidManifest.xml": build.manifest()})).problems[0]


@pytest.mark.filterwarnings("ignore:Duplicate name")
def test_hostile_files_give_a_clear_answer(settings, tmp_path):
    m, code = build.manifest(), build.dex()
    for raw, message in (
        (build.apk()[:200], "damaged"),
        (build.zip_of({"AndroidManifest.xml": m, "classes.dex": b"dex\n035\0" + b"\xff" * 999}), "built to break"),
        (build.zip_of({"base.apk": build.apk()}), "bundle"),
        (build.zip_of([("AndroidManifest.xml", m), ("AndroidManifest.xml", m), ("classes.dex", code)]), "two different"),
    ):
        with pytest.raises(apk.UnreadableApk, match=message):
            _read(settings, tmp_path, raw)
    with pytest.raises(apk.UnreadableApk, match="more than PermiSense will open"):
        _read(settings, tmp_path, build.zip_of({"AndroidManifest.xml": m, "classes.dex": bytes(3_000_000)}), max_unpacked_mb=2)
    with pytest.raises(apk.UnreadableApk, match="stopped"):
        _read(settings, tmp_path, build.apk(), timeout=0.01)
