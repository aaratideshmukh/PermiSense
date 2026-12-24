"""Storage for the reference library (known, labelled samples) and saved analyses.

Two interchangeable back ends:

* ``PostgresStore``: PostgreSQL + pgvector. Each app is a ``bit(n)`` vector and
  nearest neighbours are found with pgvector's Jaccard distance (``<%>``).
  This is what ``docker compose up`` runs.
* ``SQLiteStore``: needs no server, for local use and tests. Neighbours are
  found with the same Jaccard search in NumPy.

Both searches are exact. An approximate index (HNSW) would only pay off with far
more apps: here a full scan takes milliseconds, never misses a neighbour, and
gives both back ends the same answer.

Only the *training* split is loaded into the library, so a validation or test
app can never retrieve itself. The library remembers which split it came from
(``library_version``), so it is replaced as soon as the split changes.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Sequence

import numpy as np


@dataclass
class Neighbor:
    id: str
    label: int
    similarity: float

    def to_dict(self) -> dict:
        return asdict(self)


def jaccard_similarity(X: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Jaccard similarity between every row of X and v (0/1 arrays). Two empty sets count as identical."""
    Xb = X.astype(bool)
    vb = np.asarray(v).astype(bool)
    inter = (Xb & vb).sum(axis=1)
    union = (Xb | vb).sum(axis=1)
    out = np.ones(len(X), dtype=np.float64)
    nz = union > 0
    out[nz] = inter[nz] / union[nz]
    return out


class NumpyIndex:
    """Exact nearest-neighbour search over 0/1 vectors."""

    def __init__(self, ids: Sequence[str], X: np.ndarray, y: Sequence[int]):
        self.ids = np.asarray(ids)
        self.X = np.asarray(X, dtype=np.uint8)
        self.y = np.asarray(y, dtype=np.int64)
        self._pos = {str(i): n for n, i in enumerate(self.ids)}

    def __len__(self) -> int:
        return len(self.ids)

    def nearest(self, v: np.ndarray, k: int, exclude: set[str] | None = None) -> list[Neighbor]:
        if len(self.ids) == 0 or k <= 0:
            return []
        sims = jaccard_similarity(self.X, v)
        if exclude:
            for e in exclude:
                if e in self._pos:
                    sims[self._pos[e]] = -1.0
        # Highest similarity first; ties broken by id so results are deterministic.
        order = np.lexsort((self.ids, -sims))
        out = []
        for i in order[:k]:
            if sims[i] < 0:
                break
            out.append(Neighbor(str(self.ids[i]), int(self.y[i]), float(sims[i])))
        return out

    def vector(self, sample_id: str) -> np.ndarray | None:
        n = self._pos.get(sample_id)
        return None if n is None else self.X[n]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store(ABC):
    @abstractmethod
    def init_schema(self, n_features: int) -> None: ...

    @abstractmethod
    def load_library(self, ids: Sequence[str], X: np.ndarray, y: Sequence[int], split: str = "train",
                     version: str = "") -> int:
        """Replace the whole library with these apps. Saved analyses are kept."""

    @abstractmethod
    def library_version(self) -> str | None: ...

    @abstractmethod
    def library_size(self) -> int: ...

    @abstractmethod
    def nearest(self, v: np.ndarray, k: int, exclude: set[str] | None = None) -> list[Neighbor]: ...

    @abstractmethod
    def get_sample(self, sample_id: str) -> dict | None: ...

    @abstractmethod
    def save_analysis(self, record: dict[str, Any]) -> int: ...

    @abstractmethod
    def get_analysis(self, analysis_id: int) -> dict | None: ...

    @abstractmethod
    def list_analyses(self, limit: int = 20) -> list[dict]: ...


class SQLiteStore(Store):
    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._index: NumpyIndex | None = None

    def init_schema(self, n_features: int) -> None:
        with self._lock, self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS samples (
                    id TEXT PRIMARY KEY, label INTEGER NOT NULL, split TEXT NOT NULL,
                    features BLOB NOT NULL);
                CREATE TABLE IF NOT EXISTS analyses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,
                    source TEXT NOT NULL, sample_id TEXT, sha256 TEXT,
                    verdict TEXT NOT NULL, malware_probability REAL, payload TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                """
            )

    def load_library(self, ids, X, y, split="train", version="") -> int:
        X = np.asarray(X, dtype=np.uint8)
        rows = [(str(i), int(lbl), split, x.tobytes()) for i, lbl, x in zip(ids, y, X)]
        with self._lock, self._conn:  # one transaction: all of it or nothing
            self._conn.execute("DELETE FROM samples")
            self._conn.executemany("INSERT INTO samples (id, label, split, features) VALUES (?, ?, ?, ?)", rows)
            self._conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES ('library', ?)", (version,))
        self._index = None
        return len(rows)

    def library_version(self):
        with self._lock:
            r = self._conn.execute("SELECT value FROM meta WHERE key = 'library'").fetchone()
        return None if r is None else r["value"]

    def _lib(self) -> NumpyIndex:
        if self._index is None:
            with self._lock:
                rows = self._conn.execute("SELECT id, label, features FROM samples ORDER BY id").fetchall()
            if rows:
                X = np.stack([np.frombuffer(r["features"], dtype=np.uint8) for r in rows])
            else:
                X = np.zeros((0, 0), dtype=np.uint8)
            self._index = NumpyIndex([r["id"] for r in rows], X, [r["label"] for r in rows])
        return self._index

    def library_size(self) -> int:
        return len(self._lib())

    def nearest(self, v, k, exclude=None):
        return self._lib().nearest(v, k, exclude)

    def get_sample(self, sample_id):
        with self._lock:
            r = self._conn.execute("SELECT * FROM samples WHERE id = ?", (sample_id,)).fetchone()
        if r is None:
            return None
        return {"id": r["id"], "label": r["label"], "split": r["split"],
                "vector": np.frombuffer(r["features"], dtype=np.uint8)}

    def save_analysis(self, record):
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO analyses (created_at, source, sample_id, sha256, verdict, malware_probability, payload)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (_now(), record.get("source", "features"), record.get("sample_id"), record.get("sha256"),
                 record["verdict"], record.get("malware_probability"), json.dumps(record)),
            )
            return int(cur.lastrowid)

    def _row(self, r) -> dict:
        payload = json.loads(r["payload"])
        return {"id": r["id"], "analysis_id": r["id"], "created_at": r["created_at"], **payload}

    def get_analysis(self, analysis_id):
        with self._lock:
            r = self._conn.execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
        return None if r is None else self._row(r)

    def list_analyses(self, limit=20):
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM analyses ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [self._row(r) for r in rows]


def _bits(v: np.ndarray) -> str:
    return "".join("1" if b else "0" for b in np.asarray(v).astype(bool))


class PostgresStore(Store):
    """PostgreSQL + pgvector. Requires the `postgres` extra (psycopg, pgvector)."""

    def __init__(self, url: str):
        self.url = url
        self._lock = threading.Lock()
        self.n_features: int | None = None
        self._conn = self._connect()

    def _connect(self):
        import psycopg
        from psycopg.rows import dict_row

        return psycopg.connect(self.url, autocommit=True, row_factory=dict_row, connect_timeout=10)

    def _run(self, work):
        """Do work(connection). If the database went away (say it restarted), connect again and retry once."""
        import psycopg

        with self._lock:
            for last_try in (False, True):
                try:
                    if self._conn is None:
                        self._conn = self._connect()
                    return work(self._conn)
                except (psycopg.OperationalError, psycopg.InterfaceError):
                    old, self._conn = self._conn, None
                    try:
                        if old is not None:
                            old.close()
                    except Exception:
                        pass
                    if last_try:
                        raise

    def _exec(self, sql: str, params: Sequence | None = None, fetch: str | None = None):
        def work(conn):
            with conn.cursor() as cur:
                cur.execute(sql, params)
                if fetch == "one":
                    return cur.fetchone()
                if fetch == "all":
                    return cur.fetchall()
                return None

        return self._run(work)

    def init_schema(self, n_features: int) -> None:
        self.n_features = n_features
        self._exec("CREATE EXTENSION IF NOT EXISTS vector")
        self._exec(
            f"""CREATE TABLE IF NOT EXISTS samples (
                id TEXT PRIMARY KEY, label SMALLINT NOT NULL, split TEXT NOT NULL,
                features bit({int(n_features)}) NOT NULL)"""
        )
        self._exec("DROP INDEX IF EXISTS samples_features_hnsw")  # made by version 1.0; the search is exact now
        self._exec("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        self._exec(
            """CREATE TABLE IF NOT EXISTS analyses (
                id SERIAL PRIMARY KEY, created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                source TEXT NOT NULL, sample_id TEXT, sha256 TEXT, verdict TEXT NOT NULL,
                malware_probability DOUBLE PRECISION, payload JSONB NOT NULL)"""
        )

    def _dim(self) -> int:
        if self.n_features is None:
            row = self._exec(
                "SELECT atttypmod FROM pg_attribute WHERE attrelid = 'samples'::regclass AND attname = 'features'",
                fetch="one")
            self.n_features = int(row["atttypmod"])
        return self.n_features

    def load_library(self, ids, X, y, split="train", version="") -> int:
        n = self._dim()
        rows = [(str(i), int(lbl), split, _bits(x)) for i, lbl, x in zip(ids, y, X)]

        def work(conn):
            with conn.transaction(), conn.cursor() as cur:  # one transaction: all of it or nothing
                cur.execute("DELETE FROM samples")
                cur.executemany(
                    f"INSERT INTO samples (id, label, split, features) VALUES (%s, %s, %s, %s::bit({n}))", rows)
                cur.execute("INSERT INTO meta (key, value) VALUES ('library', %s) "
                            "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value", (version,))

        self._run(work)
        return len(rows)

    def library_version(self):
        r = self._exec("SELECT value FROM meta WHERE key = 'library'", fetch="one")
        return None if r is None else r["value"]

    def library_size(self) -> int:
        return int(self._exec("SELECT count(*) AS n FROM samples", fetch="one")["n"])

    def nearest(self, v, k, exclude=None):
        n = self._dim()
        bits = _bits(v)
        excl = list(exclude or [])
        rows = self._exec(
            f"SELECT id, label, 1 - (features <%%> %s::bit({n})) AS sim FROM samples "
            "WHERE NOT (id = ANY(%s)) "
            f"ORDER BY features <%%> %s::bit({n}), id LIMIT %s",
            (bits, excl, bits, int(k)),
            fetch="all",
        )
        return [Neighbor(r["id"], int(r["label"]), float(r["sim"])) for r in rows]

    def get_sample(self, sample_id):
        r = self._exec("SELECT id, label, split, features::text AS f FROM samples WHERE id = %s",
                       (sample_id,), fetch="one")
        if r is None:
            return None
        return {"id": r["id"], "label": r["label"], "split": r["split"],
                "vector": np.array([c == "1" for c in r["f"]], dtype=np.uint8)}

    def save_analysis(self, record):
        r = self._exec(
            "INSERT INTO analyses (source, sample_id, sha256, verdict, malware_probability, payload) "
            "VALUES (%s, %s, %s, %s, %s, %s::jsonb) RETURNING id",
            (record.get("source", "features"), record.get("sample_id"), record.get("sha256"),
             record["verdict"], record.get("malware_probability"), json.dumps(record)),
            fetch="one",
        )
        return int(r["id"])

    def _row(self, r) -> dict:
        return {"id": r["id"], "analysis_id": r["id"],
                "created_at": r["created_at"].isoformat(timespec="seconds"), **r["payload"]}

    def get_analysis(self, analysis_id):
        r = self._exec("SELECT * FROM analyses WHERE id = %s", (analysis_id,), fetch="one")
        return None if r is None else self._row(r)

    def list_analyses(self, limit=20):
        rows = self._exec("SELECT * FROM analyses ORDER BY id DESC LIMIT %s", (limit,), fetch="all")
        return [self._row(r) for r in rows]


def open_store(url: str) -> Store:
    if url.startswith(("postgresql://", "postgres://")):
        return PostgresStore(url)
    if url.startswith("sqlite:///"):
        return SQLiteStore(url[len("sqlite:///"):])
    if url == "sqlite://:memory:" or url == ":memory:":
        return SQLiteStore(":memory:")
    raise ValueError(f"unsupported DATABASE_URL: {url!r}")
