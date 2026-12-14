from permisense import data
from permisense.apk import ApkParts, features_from_parts


def test_feature_mapping(settings):
    cat = data.load(settings).catalog
    parts = ApkParts(
        permissions=["android.permission.SEND_SMS", "android.permission.INTERNET"],
        manifest_xml='<action android:name="android.intent.action.SENDTO"/>'
                     '<action android:name="android.intent.action.BOOT_COMPLETED"/>',
        methods=[("Landroid/content/Context;", "bindService"),
                 ("Ljava/lang/Class;", "getMethods"),
                 ("Lorg/apache/http/client/methods/HttpGet;", "<init>"),
                 ("Landroid/telephony/TelephonyManager;", "getDeviceId")],
        strings=["/system/bin/su", "hello"],
    )
    got = {f.name for f in cat.present(features_from_parts(cat, parts))}
    assert got == {
        "SEND_SMS", "INTERNET", "android.intent.action.SENDTO", "android.intent.action.BOOT_COMPLETED",
        "bindService", "Ljava.lang.Class.getMethods", "HttpGet.init", "TelephonyManager.getDeviceId",
        "/system/bin",
    }
    # ".SENDTO" in the manifest must not switch on the separate ".SEND" feature
    assert "android.intent.action.SEND" not in got
