"""Builds tiny, harmless APK files from scratch, so the APK reader can be tested without any real app.

The files have a real binary manifest and a real code file (classes.dex), but
the "code" is only a list of names. Nothing in it can run.
"""

from __future__ import annotations

import io
import struct
import zipfile

ANDROID = "http://schemas.android.com/apk/res/android"
NONE = 0xFFFFFFFF


def dex(classes=("Lcom/example/demo/Main;",), calls=(), strings=(), types=()) -> bytes:
    """A code file that contains `classes`, calls the methods in `calls` [(class, method), ...], and
    mentions `strings` and `types`."""
    calls = sorted({*calls, *((c, "run") for c in classes)})
    all_types = {*classes, *types, *(c for c, _ in calls), "V"}
    texts = sorted({*all_types, *(m for _, m in calls), *strings})
    string_at = {t: i for i, t in enumerate(texts)}
    type_list = sorted(all_types, key=string_at.get)
    type_at = {t: i for i, t in enumerate(type_list)}

    o_strings = 0x70
    o_types = o_strings + 4 * len(texts)
    o_protos = o_types + 4 * len(type_list)
    o_methods = o_protos + 12
    o_classes = o_methods + 8 * len(calls)
    o_data = o_classes + 32 * len(classes)

    data, offsets = bytearray(), []
    for t in texts:
        offsets.append(o_data + len(data))
        n = len(t)
        while n >= 0x80:
            data.append(n & 0x7F | 0x80)
            n >>= 7
        data.append(n)
        data += t.encode("utf-8") + b"\0"
    tables = b"".join(struct.pack("<I", o) for o in offsets)
    tables += b"".join(struct.pack("<I", string_at[t]) for t in type_list)
    tables += struct.pack("<III", string_at["V"], type_at["V"], 0)
    tables += b"".join(struct.pack("<HHI", type_at[c], 0, string_at[m]) for c, m in calls)
    tables += b"".join(struct.pack("<8I", type_at[c], 1, NONE, 0, NONE, 0, 0, 0) for c in classes)
    head = struct.pack("<20I", o_data + len(data), 0x70, 0x12345678, 0, 0, 0, len(texts), o_strings, len(type_list),
                       o_types, 1, o_protos, 0, 0, len(calls), o_methods, len(classes), o_classes, len(data), o_data)
    return b"dex\n035\0" + bytes(24) + head + tables + bytes(data)


def manifest(permissions=(), actions=(), components=(("activity", ".Main", None),), package="com.example.demo",
             target_sdk=None) -> bytes:
    """A binary AndroidManifest.xml. components = [(tag, class name, permission needed to use it or None), ...];
    the actions are put in an intent filter of the first one."""
    pool, body = ["name"], b""

    def s(text: str) -> int:
        if text not in pool:
            pool.append(text)
        return pool.index(text)

    def start(tag, *attrs):
        nonlocal body
        packed = b"".join(struct.pack("<IIIHBBI", s(ANDROID) if ns else NONE, s(n), s(v), 8, 0, 3, s(v))
                          for ns, n, v in attrs)
        body += struct.pack("<HHIII", 0x102, 16, 36 + len(packed), 1, NONE)
        body += struct.pack("<IIHHHHHH", NONE, s(tag), 20, 20, len(attrs), 0, 0, 0) + packed

    def end(tag):
        nonlocal body
        body += struct.pack("<HHIIIII", 0x103, 16, 24, 1, NONE, NONE, s(tag))

    namespace = struct.pack("<IIII", 1, NONE, s("android"), s(ANDROID))
    body += struct.pack("<HHI", 0x100, 16, 24) + namespace
    start("manifest", (False, "package", package))
    if target_sdk is not None:
        start("uses-sdk", (True, "targetSdkVersion", str(target_sdk)))
        end("uses-sdk")
    for p in permissions:
        start("uses-permission", (True, "name", p))
        end("uses-permission")
    start("application")
    for n, (tag, name, needs) in enumerate(components):
        start(tag, (True, "name", name), *([(True, "permission", needs)] if needs else []))
        if n == 0 and actions:
            start("intent-filter")
            for a in actions:
                start("action", (True, "name", a))
                end("action")
            end("intent-filter")
        end(tag)
    end("application")
    end("manifest")
    body += struct.pack("<HHI", 0x101, 16, 24) + namespace

    raw, offsets = b"", []
    for text in pool:
        offsets.append(len(raw))
        raw += struct.pack("<H", len(text)) + text.encode("utf-16-le") + b"\0\0"
    raw += bytes(-len(raw) % 4)
    begin = 28 + 4 * len(pool)
    strings = struct.pack("<HHIIIIII", 1, 28, begin + len(raw), len(pool), 0, 0, begin, 0)
    strings += b"".join(struct.pack("<I", o) for o in offsets) + raw
    ids = struct.pack("<HHII", 0x180, 8, 12, 0x01010003)  # the first text ("name") is android:name
    return struct.pack("<HHI", 3, 8, 8 + len(strings) + len(ids) + len(body)) + strings + ids + body


def zip_of(files) -> bytes:
    """files = {name: bytes} or, to repeat a name, [(name, bytes), ...]."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, content in files.items() if isinstance(files, dict) else files:
            z.writestr(name, content)
    return buf.getvalue()


def apk(calls=(), strings=(), types=(), classes=("Lcom/example/demo/Main;",), **manifest_parts) -> bytes:
    """A complete APK."""
    return zip_of({"AndroidManifest.xml": manifest(**manifest_parts),
                   "classes.dex": dex(classes, calls, strings, types)})
