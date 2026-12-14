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
    store.load_library(["s1", "s2", "s3"], X, [1, 0, 1])
    assert store.library_size() == 3
    nn = store.nearest(np.array([1, 1, 0, 0]), 2)
    assert nn[0].id == "s1" and nn[0].label == 1 and abs(nn[0].similarity - 1.0) < 1e-9
    assert nn[1].id == "s3"
    s = store.get_sample("s2")
    assert s["label"] == 0 and s["vector"].tolist() == [0, 0, 1, 1]
    aid = store.save_analysis({"verdict": "malware", "malware_probability": 0.9, "source": "features"})
    assert store.get_analysis(aid)["verdict"] == "malware"
    assert store.list_analyses(5)[0]["id"] == aid


def test_sqlite_store(tmp_path):
    _exercise(SQLiteStore(str(tmp_path / "t.db")))


@pytest.mark.skipif(not os.environ.get("PERMISENSE_TEST_POSTGRES_URL"), reason="needs PostgreSQL + pgvector")
def test_postgres_store():
    import psycopg

    url = os.environ["PERMISENSE_TEST_POSTGRES_URL"]
    with psycopg.connect(url, autocommit=True) as c:
        c.execute("DROP TABLE IF EXISTS samples, analyses")
    _exercise(open_store(url))


def test_open_store_rejects_unknown():
    with pytest.raises(ValueError):
        open_store("mysql://x")
