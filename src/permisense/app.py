"""Flask REST API and the small web console."""

from __future__ import annotations

import os
import tempfile
import threading
from importlib.util import find_spec
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from flask import Flask, abort, jsonify, request, send_from_directory
from werkzeug.exceptions import HTTPException

from . import apk as apk_mod
from . import data as data_mod
from .config import Settings, get_settings
from .engine import Engine
from .llm import LABEL_NAMES, MODES

WEB_DIR = Path(__file__).parent / "web"
HEADERS = {
    # The page may only load its own files and talk to its own server, so text from a hostile app can never run.
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
                               "img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
}


def _flag(value, name: str) -> bool:
    text = str(value).strip().lower()
    if text in ("true", "1", "yes", "on"):
        return True
    if text in ("false", "0", "no", "off"):
        return False
    abort(400, f"'{name}' must be true or false")


def _hostname(address: str) -> str | None:
    """The name in an address like "localhost:5000", or None if it makes no sense."""
    try:
        return urlsplit(f"//{address}").hostname
    except ValueError:
        return None


def _number(name: str, default: int, low: int, high: int) -> int:
    try:
        return max(low, min(int(request.args.get(name, default)), high))
    except ValueError:
        abort(400, f"'{name}' must be a whole number")


def create_app(settings: Settings | None = None, engine: Engine | None = None) -> Flask:
    settings = settings or get_settings()
    if engine is None:
        engine = Engine.from_settings(settings)
        threading.Thread(target=engine.check_claude, daemon=True).start()
    dataset = data_mod.load(settings)
    sample_lookup: dict[str, tuple[str, int]] = {}
    for split in ("train", "val", "test"):
        for i, sid in enumerate(dataset.split(split).ids):
            sample_lookup[str(sid)] = (split, i)

    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = settings.max_apk_mb * 1024 * 1024

    @app.before_request
    def only_this_site():
        """A website open in the same browser must not be able to use this server."""
        if _hostname(request.host) not in settings.allowed_hosts:
            abort(403, "This server does not answer to that name. Add it to PERMISENSE_ALLOWED_HOSTS to allow it.")
        origin = request.headers.get("Origin")
        if request.method == "POST" and origin and origin.split("://", 1)[-1] != request.host:
            abort(403, "Requests from other websites are not accepted.")

    @app.after_request
    def security_headers(response):
        response.headers.update(HEADERS)
        return response

    @app.errorhandler(HTTPException)
    def http_error(e):
        message = f"file larger than {settings.max_apk_mb} MB" if e.code == 413 else e.description
        return jsonify({"error": message}), e.code

    @app.errorhandler(Exception)
    def unexpected_error(e):
        app.logger.exception("unexpected error")
        return jsonify({"error": "Something went wrong inside PermiSense. The server's window shows the details."}), 500

    def sample_vector(sample_id: str):
        if sample_id not in sample_lookup:
            abort(404, "unknown sample id")
        split, i = sample_lookup[sample_id]
        s = dataset.split(split)
        return split, s.X[i], LABEL_NAMES[int(s.y[i])]

    def options(given) -> dict:
        mode = given.get("mode", "rag")
        if mode not in MODES:
            abort(400, f"mode must be one of {list(MODES)}")
        return {"mode": mode, "use_llm": _flag(given.get("use_llm", True), "use_llm")}

    @app.get("/")
    def index():
        return send_from_directory(WEB_DIR, "index.html")

    @app.get("/static/<path:name>")
    def static_files(name: str):
        return send_from_directory(WEB_DIR, name)

    @app.get("/api/health")
    def health():
        return jsonify({
            "status": "ok",
            "library_size": engine.store.library_size(),
            "llm_available": engine.analyst is not None and engine.llm_status != "failed",
            "llm_status": engine.llm_status,
            "llm_note": engine.llm_note,
            "model": settings.model if engine.analyst else None,
            "decider": settings.decider,
            "apk_upload": find_spec("androguard") is not None,
            "database": "postgresql" if settings.database_url.startswith("postgres") else "sqlite",
        })

    @app.get("/api/features")
    def features():
        return jsonify(engine.catalog.to_dict())

    @app.get("/api/samples")
    def samples():
        split, label = request.args.get("split", "test"), request.args.get("label")
        if split not in ("val", "test"):
            abort(400, "split must be 'val' or 'test' (training apps are the reference library)")
        if label not in (None, "", "malware", "benign"):
            abort(400, "label must be 'malware' or 'benign'")
        s = dataset.split(split)
        idx = np.arange(len(s))
        if label:
            idx = idx[s.y == (1 if label == "malware" else 0)]
        idx = np.random.default_rng(_number("seed", 0, 0, 2**32)).permutation(idx)[:_number("limit", 50, 1, 500)]
        return jsonify([
            {"id": str(s.ids[i]), "label": LABEL_NAMES[int(s.y[i])], "n_features": int(s.X[i].sum())} for i in idx
        ])

    @app.get("/api/samples/<sample_id>")
    def sample(sample_id: str):
        split, vec, label = sample_vector(sample_id)
        return jsonify({"id": sample_id, "split": split, "label": label,
                        "features": [f.name for f in engine.catalog.present(vec)]})

    @app.post("/api/analyze")
    def analyze():
        body = request.get_json(silent=True)
        kinds = [k for k in ("sample_id", "features", "vector") if isinstance(body, dict) and k in body]
        if len(kinds) != 1:
            abort(400, "send a JSON object with exactly one of 'features', 'vector' or 'sample_id'")
        kind, value, extra = kinds[0], body[kinds[0]], options(body)
        if kind == "sample_id":
            _, vec, truth = sample_vector(str(value))
            extra.update(source="sample", sample_id=str(value), true_label=truth)
        elif kind == "features":
            if not isinstance(value, list):
                abort(400, "'features' must be a list of feature names")
            try:
                vec = engine.catalog.vector([str(x) for x in value], strict=True)
            except KeyError as e:
                abort(400, e.args[0])
        else:
            n = len(engine.catalog)
            if not (isinstance(value, list) and len(value) == n
                    and all(isinstance(x, (int, float)) and x in (0, 1) for x in value)):
                abort(400, f"'vector' must be {n} zeros and ones")
            vec = np.array(value, dtype=np.uint8)
        return jsonify(engine.analyze(vec, **extra))

    @app.post("/api/analyze/apk")
    def analyze_apk():
        upload = request.files.get("file")
        if upload is None or not upload.filename:
            abort(400, "upload an APK as multipart field 'file'")
        extra = options(request.form)
        fd, tmp = tempfile.mkstemp(suffix=".apk")
        os.close(fd)
        tmp_path = Path(tmp)
        try:
            upload.save(tmp_path)
            with open(tmp_path, "rb") as fh:
                if fh.read(4) != b"PK\x03\x04":
                    abort(400, "not an APK (APKs are zip files)")
            sha = apk_mod.sha256_file(tmp_path)
            try:
                found = apk_mod.read_apk(settings.catalog_json, tmp_path, settings.apk_timeout, settings.max_unpacked_mb)
            except apk_mod.ReaderMissing as e:
                abort(501, str(e))
            except apk_mod.UnreadableApk as e:
                abort(422, str(e))
            return jsonify(engine.analyze(found.vector(engine.catalog), source="apk", sha256=sha, apk=found, **extra))
        finally:
            tmp_path.unlink(missing_ok=True)  # the upload is never kept

    @app.get("/api/analyses")
    def analyses():
        return jsonify(engine.store.list_analyses(_number("limit", 20, 1, 200)))

    @app.get("/api/analyses/<int(max=2147483647):analysis_id>")
    def analysis(analysis_id: int):
        return jsonify(engine.store.get_analysis(analysis_id) or abort(404, "not found"))

    return app
