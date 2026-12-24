"""Turn an APK file into the 215 features the models were trained on.

The APK is only *read*: its manifest and the tables of names in its code files.
Nothing is installed, run or even followed. Uploads can be hostile, so
``read_apk`` does the reading in a separate process with a time limit, a memory
limit (on Linux), a cap on unpacked size, and no API key in its environment.

A feature must mean the same here as in the training data, or the models would
be judging something they never learned. The dataset comes without its
extraction tool, but its rules show in the data (n = apps in Drebin-215):

* Permission names count wherever they appear in the manifest. STATUS_BAR is on in
  all 150 apps that ask for EXPAND_STATUS_BAR, SET_WALLPAPER in all 101 that name
  the SET_WALLPAPER *intent*, and BIND_DEVICE_ADMIN, which is only ever written on
  a component and never requested, is on in 1.9% of apps.
* Intents count only in the manifest, never in code: just 5% of the 807 apps with
  CALL_PHONE have the CALL intent, although nearly all must use it in code.
* Commands are pieces of text in the code. "mount" is on in 72% of apps, because
  "amount" and "mounted" contain it.
* Class names count anywhere in the code, also inside method signatures:
  HttpUriRequest is on in 99.6% of apps that create an HttpGet.
* Bare class names match as part of a longer name (SecretKey and KeySpec are on in
  all 3,792 apps with SecretKeySpec); bare method names only as a whole word
  ("transact" does not match "transaction").
* "Context.bindService" is literal text, not a call: 0.5% of apps that call
  bindService have it.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from .features import COMMAND, NEWER_PERMISSIONS, PERMISSION, Feature, FeatureCatalog

LAST_API_IN_TRAINING_DATA = 17   # Android 4.2, November 2012
MAX_CODE_FILE_MB = 100           # one classes.dex; real ones stay far below, because they hold at most 65,536 methods
MAX_NAMES = 2_000_000            # names in one classes.dex
_ANDROID = "{http://schemas.android.com/apk/res/android}"
_SECRETS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "DATABASE_URL")


class UnreadableApk(ValueError):
    """The file could not be read as an Android app. The message is safe to show to the user."""


class ReaderMissing(RuntimeError):
    """androguard, the optional package that decodes the manifest, is not installed."""


@dataclass
class ApkResult:
    features: dict[str, str]        # feature name -> the text that switched it on
    problems: list[str]             # reasons why this app cannot be called benign
    newer_permissions: list[str]    # powerful permissions the models know nothing about
    package: str | None = None
    target_sdk: int | None = None

    def vector(self, catalog: FeatureCatalog) -> np.ndarray:
        return catalog.vector(self.features, strict=True)


# ------------------------------------------------------------------ matching

def _manifest_only(f: Feature) -> bool:
    # A few permissions and one intent are filed under "API call signature" in the dataset.
    return f.category == PERMISSION or "intent.action." in f.name or re.fullmatch(r"[A-Z]+(_[A-Z]+)+", f.name) is not None


def _rank(name: str, found: str) -> int:
    """How clearly a text shows a feature. 0: it is the name itself, 1: a word in a longer text, 2: part of a longer word."""
    if found == name or found.endswith(f"/{name};") or (
            found.endswith(f"permission.{name}") and found.startswith(("android.", "com.android."))):
        return 0
    return 1 if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", found) else 2


def explain_match(name: str, found: str) -> str | None:
    """A few words for the report when the text that switched a feature on is not simply its name."""
    rank = _rank(name, found)
    if rank == 0:
        return None
    if found.endswith(f"permission.{name}"):
        return f'only as the app\'s own permission "{found}", which gives it no such power'
    return f'found in "{found}"' if rank == 1 else f'only as part of "{found}"'


def _clearest(name: str, texts: Iterable[str]) -> str | None:
    """The text that shows this feature best, shortened around the name."""
    best = min((t for t in texts if name in t), key=lambda t: _rank(name, t), default=None)
    if best is None or len(best) <= 120:
        return best
    start = max(0, best.index(name) - 50)
    end = start + 50 + len(name) + 50
    return ("…" if start else "") + best[start:end] + ("…" if end < len(best) else "")


def match_manifest(catalog: FeatureCatalog, xml: str) -> dict[str, str]:
    """Features found in the manifest, each with the text that switched it on."""
    # Newer names did not exist when the data was collected: REQUEST_INSTALL_PACKAGES must not count as INSTALL_PACKAGES.
    values = [v for v in dict.fromkeys(re.findall(r'"([^"]*)"', xml)) if v.rsplit(".", 1)[-1] not in NEWER_PERMISSIONS]
    hits = {f.name: _clearest(f.name, values) for f in catalog if _manifest_only(f)}
    return {name: hit for name, hit in hits.items() if hit is not None}


def match_code(catalog: FeatureCatalog, strings: list[str], methods: Iterable[tuple[str, str]],
               so_far: dict[str, str] | None = None) -> dict[str, str]:
    """Features found in one code file, added to those found so far (a clearer match replaces a weaker one)."""
    words, text = set(strings), "\n".join(strings)
    names: set[str] = set()   # all the spellings the dataset uses for classes and method calls
    for t in strings:
        if len(t) > 2 and t[-1] == ";" and t.lstrip("[")[:1] == "L":
            dotted = t.lstrip("[")[1:-1].replace("/", ".")
            names.update((dotted, f"L{dotted}"))
    for cls, method in methods:
        dotted = cls.lstrip("[")[1:-1].replace("/", ".")
        method = "init" if method == "<init>" else method
        names.update((f"{re.split(r'[.$]', dotted)[-1]}.{method}", f"L{dotted}.{method}"))

    found = dict(so_far or {})
    for f in catalog:
        old = _rank(f.name, found[f.name]) if f.name in found else 3
        if _manifest_only(f) or old == 0:
            continue
        # Commands, bare class names and "Context.bindService" count as pieces of text, everything else as whole names.
        as_text = f.category == COMMAND or f.name == "Context.bindService" or ("." not in f.name and f.name[0].isupper())
        hit = None
        if f.name in words or (f.name in names and not as_text):
            hit = f.name
        elif as_text and f.name in text:
            hit = _clearest(f.name, strings)
        if hit is not None and _rank(f.name, hit) < old:
            found[f.name] = hit
    return found


# ------------------------------------------------------------------ reading

def read_dex(data: bytes) -> tuple[list[str], list[tuple[str, str]], set[str]]:
    """The names in one code file (classes.dex): all strings, all methods it mentions, all classes it contains.

    Only the tables at the start of the file are read. Every offset is checked by
    NumPy or by slicing, so a damaged file gives an error, not a crash.
    """
    if data[:4] != b"dex\n" or len(data) < 0x70:
        raise UnreadableApk("The code file is damaged or in an unknown format.")
    n_str, o_str, n_typ, o_typ, *_, n_met, o_met, n_cls, o_cls = struct.unpack_from("<12I", data, 0x38)
    if n_str > MAX_NAMES:
        raise UnreadableApk("The code file is built to break readers.")
    strings, total = [], 0
    for pos in np.frombuffer(data, "<u4", n_str, o_str).tolist():
        while data[pos] & 0x80:   # skip the length, stored in 1 to 5 bytes
            pos += 1
        end = data.index(b"\0", pos + 1)
        total += end - pos
        if total > len(data):     # honest files never store overlapping strings
            raise UnreadableApk("The code file is built to break readers.")
        strings.append(data[pos + 1:end].decode("utf-8", "replace"))
    types = [strings[i] for i in np.frombuffer(data, "<u4", n_typ, o_typ).tolist()]
    table = np.frombuffer(data, np.dtype([("cls", "<u2"), ("proto", "<u2"), ("name", "<u4")]), n_met, o_met)
    methods = [(types[c], strings[n]) for c, n in zip(table["cls"].tolist(), table["name"].tolist())]
    defined = np.frombuffer(data, "<u4", n_cls * 8, o_cls).reshape(-1, 8)[:, 0].tolist()
    return strings, methods, {types[i][1:-1].replace("/", ".") for i in defined}


def _read_manifest(raw: bytes) -> tuple[str, str | None, int | None, list[str]]:
    """The manifest as text, the package name, the Android version it is made for, and its screens, services, ..."""
    try:
        from androguard.core.axml import AXMLPrinter
    except ImportError as e:  # pragma: no cover - depends on the optional extra
        raise ReaderMissing("Reading APK files needs androguard: pip install -e \".[apk]\"") from e
    try:
        from loguru import logger

        logger.disable("androguard")  # it logs a lot
    except ImportError:  # pragma: no cover
        pass

    axml = AXMLPrinter(raw)
    root = axml.get_xml_obj()
    if root is None or root.tag != "manifest":
        raise UnreadableApk("The app's manifest is damaged.")
    package, components, target = root.get("package"), [], None
    for e in root.iter("activity", "service", "receiver", "provider"):
        n = e.get(f"{_ANDROID}name") or e.get("name")
        if n:  # ".Main" and "Main" are short for "<package>.Main"
            components.append(f"{package}{n}" if n.startswith(".") else n if "." in n else f"{package}.{n}")
    for e in root.iter("uses-sdk"):
        level = e.get(f"{_ANDROID}targetSdkVersion") or e.get(f"{_ANDROID}minSdkVersion") or ""
        target = int(level) if level.isdigit() else None
    return axml.get_xml().decode("utf-8", "replace"), package, target, components


def _open_apk(z: zipfile.ZipFile, max_unpacked_mb: int) -> tuple[zipfile.ZipInfo, list[zipfile.ZipInfo]]:
    """The manifest and the code files, after checking that they are safe to unpack."""
    files = {i.filename: i for i in z.infolist()}
    if "AndroidManifest.xml" not in files:
        if any(n.lower().endswith(".apk") for n in files):
            raise UnreadableApk("This is a bundle of several APKs (.xapk or .apks). Unzip it and upload the main one, "
                                "usually called base.apk or named after the app.")
        raise UnreadableApk("There is no AndroidManifest.xml inside, so this is not an Android app.")
    manifest = files["AndroidManifest.xml"]
    code = [files[n] for n in sorted(files, key=lambda n: (len(n), n)) if re.fullmatch(r"classes\d*\.dex", n)]
    if sum(i.filename in {f.filename for f in (manifest, *code)} for i in z.infolist()) > 1 + len(code):
        raise UnreadableApk("This file holds two different versions of its own code or manifest, a trick to show "
                            "scanners one app and phones another. Treat it as hostile.")
    mb = 1024 * 1024
    unpacked = manifest.file_size + sum(f.file_size for f in code)
    if (unpacked > max_unpacked_mb * mb or manifest.file_size > 20 * mb
            or any(f.file_size > MAX_CODE_FILE_MB * mb for f in code)):
        raise UnreadableApk(f"This app unpacks to {unpacked / mb:,.0f} MB, more than PermiSense will open.")
    for f in (manifest, *code):
        f.flag_bits &= ~1   # Android ignores the "encrypted" mark; malware sets it to stop tools like this
    return manifest, code


def scan_apk(catalog: FeatureCatalog, path: Path, max_unpacked_mb: int = 400) -> ApkResult:
    """Read an APK in this process. The web app uses ``read_apk``, which adds the safety limits."""
    try:
        with zipfile.ZipFile(path) as z:
            manifest, code = _open_apk(z, max_unpacked_mb)
            xml, package, target, components = _read_manifest(z.read(manifest))
            found, classes = match_manifest(catalog, xml), set()
            for f in code:   # one at a time, so a huge app does not need huge memory
                strings, methods, defined = read_dex(z.read(f))
                found = match_code(catalog, strings, methods, found)
                classes |= defined
    except (UnreadableApk, ReaderMissing):
        raise
    except zipfile.BadZipFile as e:
        raise UnreadableApk("This is not a readable APK. The file is damaged, or built to break readers.") from e
    except Exception as e:
        raise UnreadableApk("This app is damaged, or built to break readers.") from e

    problems, missing = [], [c for c in components if c not in classes]
    if not code:
        problems.append("There is no code in this file, so there is almost nothing to judge.")
    elif len(missing) * 2 > len(components):
        problems.append(f"The real code looks hidden (packed): {len(missing)} of the {len(components)} screens and "
                        "services named in its manifest are missing from its code.")
    named = {v.rsplit(".", 1)[-1] for v in re.findall(r'"(android\.permission\.[^"]*)"', xml)}
    return ApkResult(found, problems, [p for p in NEWER_PERMISSIONS if p in named], package, target)


def read_apk(catalog_json: Path, path: Path, timeout: int = 60, max_unpacked_mb: int = 400) -> ApkResult:
    """Read an APK in a separate process, so a hostile file can neither hang nor crash the server."""
    env = {k: v for k, v in os.environ.items() if k not in _SECRETS}
    env.update(PYTHONIOENCODING="utf-8", OPENBLAS_NUM_THREADS="1")
    cmd = [sys.executable, "-m", "permisense.apk", str(catalog_json), str(path), str(max_unpacked_mb)]
    try:
        run = subprocess.run(cmd, capture_output=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired as e:
        raise UnreadableApk(f"Reading this app took more than {timeout} seconds, so it was stopped.") from e
    try:
        out = json.loads(run.stdout.decode("utf-8"))
    except ValueError as e:
        raise UnreadableApk("The reader crashed on this app. It is damaged, or built to break readers.") from e
    if "missing" in out:
        raise ReaderMissing(out["missing"])
    if "error" in out:
        raise UnreadableApk(out["error"])
    return ApkResult(**out)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _main(catalog_json: str, path: str, max_unpacked_mb: str) -> None:
    try:
        import resource  # Linux and macOS only

        resource.setrlimit(resource.RLIMIT_AS, (3 << 30, 3 << 30))
    except (ImportError, ValueError, OSError):
        pass
    items = json.loads(Path(catalog_json).read_text(encoding="utf-8"))
    catalog = FeatureCatalog([Feature(i["index"], i["name"], i["category"]) for i in items])
    try:
        out = asdict(scan_apk(catalog, Path(path), int(max_unpacked_mb)))
    except UnreadableApk as e:
        out = {"error": str(e)}
    except ReaderMissing as e:
        out = {"missing": str(e)}
    print(json.dumps(out))


if __name__ == "__main__":
    _main(*sys.argv[1:])
