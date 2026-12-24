import dataclasses

import joblib
import numpy as np

from permisense import data
from permisense.engine import Engine
from permisense.models import Detector, hide_in_normal_apps, load_or_train


def test_hidden_copies_keep_every_malware_feature():
    malware = np.array([[1, 0, 0, 1]], dtype=np.uint8)
    copies = hide_in_normal_apps(malware, np.array([[0, 1, 1, 0]], dtype=np.uint8), np.random.default_rng(0))
    assert len(copies) == 6 and (copies >= malware).all() and copies.sum() > 12


def test_a_stale_model_is_trained_again(settings, tmp_path):
    ds, path = data.load(settings), tmp_path / "m.joblib"
    first = load_or_train(ds, path)
    assert load_or_train(ds, path).fingerprint == first.fingerprint == ds.fingerprint
    joblib.dump({"not": "a detector"}, path)                                     # an old or foreign file
    assert isinstance(load_or_train(ds, path), Detector)
    joblib.dump(dataclasses.replace(first, fingerprint="another split"), path)   # trained on other data
    assert load_or_train(ds, path).fingerprint == ds.fingerprint


def test_a_stale_library_is_replaced_and_analyses_are_kept(settings, tmp_path):
    s = dataclasses.replace(settings, database_url=f"sqlite:///{(tmp_path / 'x.db').as_posix()}")
    store = Engine.from_settings(s, use_llm=False).store
    kept = store.save_analysis({"verdict": "malware", "source": "features"})
    store.load_library(["old"], np.zeros((1, 14), dtype=np.uint8), [1], version="old split")
    again = Engine.from_settings(s, use_llm=False).store
    assert again.library_size() == len(data.load(settings).train) and again.get_sample("old") is None
    assert again.get_analysis(kept)["verdict"] == "malware"
