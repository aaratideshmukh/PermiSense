import numpy as np

from permisense import data


def test_cleaning_stats(settings):
    ds = data.load(settings)
    st = ds.stats
    assert st["dropped_missing_values"] == 1
    assert st["conflicting_vectors_dropped"] >= 1
    assert st["duplicate_rows_removed"] >= 40
    assert st["unique_samples"] == len(ds.train) + len(ds.val) + len(ds.test)


def test_splits_share_no_apps(settings):
    ds = data.load(settings)
    keys = {name: {x.tobytes() for x in ds.split(name).X} for name in data.SPLITS}
    ids = {name: set(ds.split(name).ids) for name in data.SPLITS}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not keys[a] & keys[b], f"identical feature vectors in {a} and {b}"
        assert not ids[a] & ids[b]


def test_splits_are_stratified(settings):
    ds = data.load(settings)
    rates = [ds.split(n).y.mean() for n in data.SPLITS]
    assert max(rates) - min(rates) < 0.08


def test_prepare_is_deterministic(settings):
    a = data.load(settings)
    b = data.prepare(settings)
    assert np.array_equal(a.test.ids, b.test.ids)


def test_catalog(settings):
    ds = data.load(settings)
    v = ds.catalog.vector(["SEND_SMS", "chmod"])
    assert v.sum() == 2
    assert [f.name for f in ds.catalog.present(v)] == ["SEND_SMS", "chmod"]
    assert "text messages" in ds.catalog.get("SEND_SMS").describe()
