import os

import numpy as np
import pytest

from permisense.store import NumpyIndex, SQLiteStore, jaccard_similarity, open_store


def test_jaccard():
    X = np.array([[1, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]], dtype=np.uint8)
    v = np.array([1, 1, 0, 0])
    assert jaccard_similarity(X, v).tolist() == [1.0, 0.5, 0.0]
    assert jaccard_similarity(X[2:], np.zeros(4))[0] == 1.0  # two empty apps are identical


def test_numpy_index_order_and_exclude():
    X = np.array([[1, 1, 0], [1, 0, 0], [1, 1, 1]], dtype=np.uint8)
    idx = NumpyIndex(["a", "b", "c"], X, [1, 0, 1])
    got = idx.nearest(np.array([1, 1, 0]), 2)
    assert [n.id for n in got] == ["a", "b"] or [n.id for n in got] == ["a", "c"]
    assert got[0].id == "a" and got[0].similarity == 1.0
    assert "a" not in [n.id for n in idx.nearest(np.array([1, 1, 0]), 3, exclude={"a"})]


def _exercise(store):
    store.init_schema(4)
    X = np.array([[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 0, 0]], dtype=np.uint8)
    store.load_library(["old"], X[:1], [1], version="v0")
    store.load_library(["s1", "s2", "s3"], X, [1, 0, 1], version="v1")   # replaces the whole library
    assert store.library_size() == 3 and store.library_version() == "v1" and store.get_sample("old") is None
    nn = store.nearest(np.array([1, 1, 0, 0]), 2)
    assert nn[0].id == "s1" and nn[0].label == 1 and abs(nn[0].similarity - 1.0) < 1e-9
    assert nn[1].id == "s3"
    s = store.get_sample("s2")
    assert s["label"] == 0 and s["vector"].tolist() == [0, 0, 1, 1]
    aid = store.save_analysis({"verdict": "malware", "malware_probability": 0.9, "source": "features"})
    assert store.get_analysis(aid)["verdict"] == "malware"
    assert store.list_analyses(5)[0]["id"] == aid
    store.load_library(["s1"], X[:1], [1], version="v2")
    assert store.library_size() == 1 and store.get_analysis(aid)   # saved reports stay


def test_sqlite_store(tmp_path):
    _exercise(SQLiteStore(str(tmp_path / "t.db")))


@pytest.fixture
def postgres():
    url = os.environ.get("PERMISENSE_TEST_POSTGRES_URL")
    if not url:
        pytest.skip("needs PostgreSQL + pgvector (PERMISENSE_TEST_POSTGRES_URL)")
    import psycopg

    with psycopg.connect(url, autocommit=True) as c:
        c.execute("DROP TABLE IF EXISTS samples, analyses, meta")
    return open_store(url)


def test_postgres_store(postgres):
    _exercise(postgres)


def test_postgres_finds_the_same_neighbours_as_sqlite(postgres):
    rng = np.random.default_rng(3)
    X = (rng.random((400, 30)) < rng.random((400, 1))).astype(np.uint8)   # small and large apps, many equal distances
    X = X[X.any(axis=1)]
    y, ids = rng.integers(0, 2, len(X)), [f"app-{i:05d}" for i in range(len(X))]
    exact = NumpyIndex(ids, X, y)
    postgres.init_schema(30)
    postgres.load_library(ids, X, y, version="v1")
    for i in range(25):
        got, want = postgres.nearest(X[i], 8, exclude={ids[i]}), exact.nearest(X[i], 8, exclude={ids[i]})
        assert [(n.id, n.label) for n in got] == [(n.id, n.label) for n in want]
        assert np.allclose([n.similarity for n in got], [n.similarity for n in want])


def test_postgres_store_survives_a_lost_connection(postgres):
    import psycopg

    postgres.init_schema(4)
    with psycopg.connect(postgres.url, autocommit=True) as c:
        c.execute("SELECT pg_terminate_backend(%s)", (postgres._conn.info.backend_pid,))
    assert postgres.library_size() == 0


def test_open_store_rejects_unknown():
    with pytest.raises(ValueError):
        open_store("mysql://x")
