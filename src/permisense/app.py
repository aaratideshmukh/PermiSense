"""Flask REST API and the small web console."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request, send_from_directory

from . import data as data_mod
from .config import Settings, get_settings
from .engine import Engine
from .llm import MODES

WEB_DIR = Path(__file__).parent / "web"


def _error(message: str, status: int):
    return jsonify({"error": message}), status


def create_app(settings: Settings | None = None, engine: Engine | None = None) -> Flask:
    settings = settings or get_settings()
    engine = engine or Engine.from_settings(settings)
    dataset = data_mod.load(settings)
    sample_lookup: dict[str, tuple[str, int]] = {}
    for split in ("train", "val", "test"):
        s = dataset.split(split)
        for i, sid in enumerate(s.ids):
            sample_lookup[str(sid)] = (split, i)

    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = settings.max_apk_mb * 1024 * 1024

    def sample_vector(sample_id: str):
        hit = sample_lookup.get(sample_id)
        if hit is None:
            return None
        split, i = hit
        s = dataset.split(split)
        return split, s.X[i], int(s.y[i])

    def options():
        body = request.get_json(silent=True) or {}
        mode = body.get("mode", request.form.get("mode", "rag"))
        if mode not in MODES:
            raise ValueError(f"mode must be one of {list(MODES)}")
        use_llm = body.get("use_llm", request.form.get("use_llm", "true"))
        use_llm = use_llm if isinstance(use_llm, bool) else str(use_llm).lower() != "false"
        return mode, use_llm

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
            "llm_available": engine.analyst is not None,
            "llm_note": engine.llm_unavailable_reason,
            "model": settings.model if engine.analyst else None,
            "database": "postgresql" if settings.database_url.startswith("postgres") else "sqlite",
        })

    @app.get("/api/features")
    def features():
        return jsonify(engine.catalog.to_dict())

    @app.get("/api/samples")
    def samples():
        split = request.args.get("split", "test")
        if split not in ("val", "test"):
            return _error("split must be 'val' or 'test' (training apps are the reference library)", 400)
        label = request.args.get("label")
        limit = min(int(request.args.get("limit", 50)), 500)
        s = dataset.split(split)
        idx = np.arange(len(s))
        if label in ("malware", "benign"):
            idx = idx[s.y == (1 if label == "malware" else 0)]
        rng = np.random.default_rng(int(request.args.get("seed", 0)))
        idx = rng.permutation(idx)[:limit]
        return jsonify([
            {"id": str(s.ids[i]), "label": "malware" if s.y[i] else "benign", "n_features": int(s.X[i].sum())}
            for i in idx
        ])

    @app.get("/api/samples/<sample_id>")
    def sample(sample_id: str):
        hit = sample_vector(sample_id)
        if hit is None:
            return _error("unknown sample id", 404)
        split, vec, label = hit
        return jsonify({"id": sample_id, "split": split, "label": "malware" if label else "benign",
                        "features": [f.name for f in engine.catalog.present(vec)]})

    @app.post("/api/analyze")
    def analyze():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return _error("send a JSON object with 'features', 'vector' or 'sample_id'", 400)
        try:
            mode, use_llm = options()
        except ValueError as e:
            return _error(str(e), 400)

        sample_id, truth = None, None
        if "sample_id" in body:
            hit = sample_vector(str(body["sample_id"]))
            if hit is None:
                return _error("unknown sample id", 404)
            _, vec, truth = hit
            sample_id, source = str(body["sample_id"]), "sample"
        elif "features" in body:
            if not isinstance(body["features"], list):
                return _error("'features' must be a list of feature names", 400)
            try:
                vec = engine.catalog.vector([str(x) for x in body["features"]], strict=True)
            except KeyError as e:
                return _error(str(e.args[0]), 400)
            source = "features"
        elif "vector" in body:
            vec = np.asarray(body["vector"])
            if vec.shape != (len(engine.catalog),) or not np.isin(vec, (0, 1)).all():
                return _error(f"'vector' must be {len(engine.catalog)} zeros and ones", 400)
            source = "features"
        else:
            return _error("send 'features', 'vector' or 'sample_id'", 400)

        report = engine.analyze(vec, source=source, sample_id=sample_id, mode=mode, use_llm=use_llm)
        if truth is not None:
            report["true_label"] = "malware" if truth else "benign"
        return jsonify(report)

    @app.post("/api/analyze/apk")
    def analyze_apk():
        from . import apk as apk_mod

        upload = request.files.get("file")
        if upload is None or not upload.filename:
            return _error("upload an APK as multipart field 'file'", 400)
        try:
            mode, use_llm = options()
        except ValueError as e:
            return _error(str(e), 400)
        fd, tmp = tempfile.mkstemp(suffix=".apk")
        os.close(fd)
        tmp_path = Path(tmp)
        try:
            upload.save(tmp_path)
            with open(tmp_path, "rb") as fh:
                if fh.read(4) != b"PK\x03\x04":
                    return _error("not an APK (APKs are zip files)", 400)
            sha = apk_mod.sha256_file(tmp_path)
            try:
                vec, parts = apk_mod.extract(engine.catalog, tmp_path)
            except RuntimeError as e:
                return _error(str(e), 501)
            except Exception as e:
                return _error(f"could not parse APK: {type(e).__name__}", 422)
            report = engine.analyze(vec, source="apk", sha256=sha, mode=mode, use_llm=use_llm)
            report["package"] = parts.package
            return jsonify(report)
        finally:
            tmp_path.unlink(missing_ok=True)  # the upload is never kept

    @app.get("/api/analyses")
    def analyses():
        limit = min(int(request.args.get("limit", 20)), 200)
        return jsonify(engine.store.list_analyses(limit))

    @app.get("/api/analyses/<int:analysis_id>")
    def analysis(analysis_id: int):
        rec = engine.store.get_analysis(analysis_id)
        return jsonify(rec) if rec else _error("not found", 404)

    @app.errorhandler(413)
    def too_large(_e):
        return _error(f"file larger than {settings.max_apk_mb} MB", 413)

    return app
