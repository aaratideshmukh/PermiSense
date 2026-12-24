import json

import numpy as np

from permisense import cli, data, robustness
from permisense.models import Detector
from permisense.report import write_report


def test_attacks_only_add_features(settings):
    ds = data.load(settings)
    X = ds.test.X[ds.test.y == 1][:5]
    worse = robustness.add_worst(lambda Z: Z[:, 0] - Z[:, 1].astype(float), X, n=1)
    assert (worse >= X).all() and (worse.sum(axis=1) <= X.sum(axis=1) + 1).all()
    assert worse[:, 1].all()    # feature 1 lowers this score, so it is the one that gets added


def test_harmless_features_come_from_normal_apps(settings):
    ds = data.load(settings)
    names = {ds.catalog.names[i] for i in robustness.most_harmless(ds, 3)}
    assert names == {"bindService", "transact", "INTERNET"}


def test_padding_with_harmless_features_does_not_change_the_second_look(settings):
    ds = data.load(settings)
    det = Detector.train(ds, trees=50)
    X = ds.test.X.copy()
    X[:, [i for i in range(X.shape[1]) if i not in det.suspicious]] = 1
    assert np.array_equal(det.second_score(X), det.second_score(ds.test.X))


def test_alarms_when_malware_is_rare():
    assert robustness.alarms_that_are_real(1.0, 0.0, 0.01) == 1.0
    assert abs(robustness.alarms_that_are_real(0.95, 0.02, 0.01) - 0.324) < 0.001


def test_baselines_and_report_end_to_end(settings, capsys):
    cli.main(["baselines"])
    saved = json.loads((settings.results_dir / "baselines.json").read_text(encoding="utf-8"))
    assert {"attacks", "review", "familiarity", "leakage_check"} <= set(saved)
    text = write_report(settings).read_text(encoding="utf-8")
    assert "Can it be fooled?" in text and "When malware is rare" in text
    cli.main(["eval-llm", "--n", "5"])
    assert "Nothing was sent" in capsys.readouterr().out
