import json

import pytest

from permisense import cli


def test_a_wrong_amount_is_refused(settings, capsys):
    for bad in (["--max-usd", "nan"], ["--max-usd", "-1"], ["--max-usd", "inf"], ["--n", "0"], ["--n", "many"]):
        with pytest.raises(SystemExit):
            cli.main(["eval-llm", *bad])
        assert "must be" in capsys.readouterr().err


def test_problems_are_explained_without_a_traceback(settings, monkeypatch, tmp_path):
    monkeypatch.setenv("PERMISENSE_LLM", "off")
    with pytest.raises(SystemExit, match="did you mean SEND_SMS"):
        cli.main(["analyze", "SEND_SM"])
    monkeypatch.setenv("PERMISENSE_DATA_DIR", str(tmp_path))
    with pytest.raises(SystemExit, match="permisense prepare"):
        cli.main(["baselines"])


def test_analyze_prints_a_report(settings, monkeypatch, capsys):
    monkeypatch.setenv("PERMISENSE_LLM", "off")
    cli.main(["analyze", "SEND_SMS", "READ_PHONE_STATE"])
    printed = capsys.readouterr()
    assert json.loads(printed.out)["decided_by"] == "random_forest"   # nothing but the report, so scripts can read it
    assert "Starting" in printed.err
