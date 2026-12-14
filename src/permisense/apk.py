"""Static feature extraction from an APK file.

The APK is only *read* (parsed as a zip + manifest + DEX bytecode with
androguard); it is never installed or executed. The result is the same 0/1
vector over the 215 Drebin features that the rest of PermiSense uses.

This is an approximation of the original Drebin extractor: permissions and
intents are read from the manifest; API features are matched against the
classes and methods the code references; command features against string
constants in the code.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from .features import COMMAND, INTENT, PERMISSION, FeatureCatalog


@dataclass
class ApkParts:
    permissions: list[str]          # e.g. "android.permission.SEND_SMS"
    manifest_xml: str
    methods: list[tuple[str, str]]  # (class descriptor "Landroid/telephony/SmsManager;", method name)
    strings: list[str]
    package: str | None = None


def _code_tokens(methods: Iterable[tuple[str, str]]) -> set[str]:
    """All the spellings Drebin feature names use for a class/method reference."""
    tokens: set[str] = set()
    for cls_desc, meth in methods:
        dotted = cls_desc.strip()
        if dotted.startswith("L") and dotted.endswith(";"):
            dotted = dotted[1:-1]
        dotted = dotted.replace("/", ".")
        simple = dotted.rsplit(".", 1)[-1].split("$")[-1]
        name = "init" if meth in ("<init>", "<clinit>") else meth
        tokens.update({
            dotted, simple, meth, name,
            f"L{dotted}", f"L{dotted}.{name}",
            f"{simple}.{name}", f"{dotted}.{name}",
        })
    return tokens


def features_from_parts(catalog: FeatureCatalog, parts: ApkParts) -> np.ndarray:
    perms = {p.rsplit(".", 1)[-1] for p in parts.permissions}
    tokens = _code_tokens(parts.methods)
    strings = set(parts.strings)
    vec = np.zeros(len(catalog), dtype=np.uint8)
    for f in catalog:
        if f.category == PERMISSION:
            hit = f.name in perms
        elif f.category == INTENT:
            # Match the quoted attribute value so ".SEND" does not also match ".SENDTO".
            hit = f'"{f.name}"' in parts.manifest_xml or f.name in strings
        elif f.category == COMMAND:
            hit = any(f.name in s for s in strings)
        else:  # API call signature (a few are intent actions used from code)
            hit = f.name in tokens or f.name in strings
        vec[f.index] = 1 if hit else 0
    return vec


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_apk(path: Path) -> ApkParts:
    """Parse an APK with androguard (optional dependency: pip install 'permisense[apk]')."""
    try:
        from androguard.misc import AnalyzeAPK
    except ImportError as e:  # pragma: no cover - depends on optional extra
        raise RuntimeError("APK analysis needs androguard: pip install 'permisense[apk]'") from e
    try:  # androguard logs a lot through loguru; keep the server log readable
        from loguru import logger

        logger.disable("androguard")
    except ImportError:  # pragma: no cover
        pass

    a, _dexes, dx = AnalyzeAPK(str(path))
    methods = [(m.class_name, m.name) for m in dx.get_methods()]
    strings = [s.get_value() for s in dx.get_strings()]
    try:
        manifest = a.get_android_manifest_axml().get_xml()
        manifest = manifest.decode("utf-8", "replace") if isinstance(manifest, bytes) else str(manifest)
    except Exception:
        manifest = ""
    return ApkParts(list(a.get_permissions()), manifest, methods, strings, a.get_package())


def extract(catalog: FeatureCatalog, path: Path) -> tuple[np.ndarray, ApkParts]:
    parts = parse_apk(path)
    return features_from_parts(catalog, parts), parts
