from datetime import datetime

from tidequant.runs import append_index, list_runs, new_run_id, run_dir


def test_new_run_id_format():
    rid = new_run_id("baseline_lightgbm", None, datetime(2026, 12, 3, 13, 15, 0))
    assert rid == "20261203-131500-baseline_lightgbm"


def test_new_run_id_with_tag():
    rid = new_run_id("exp", "t1", datetime(2026, 12, 3, 13, 15, 0))
    assert rid == "20261203-131500-exp-t1"


def test_new_run_id_sanitizes_experiment():
    rid = new_run_id("my exp/v1", None, datetime(2026, 12, 3, 13, 15, 0))
    assert "/" not in rid and " " not in rid


def test_append_and_list_runs(tmp_path):
    append_index({"run_id": "a", "experiment": "x"}, tmp_path)
    append_index({"run_id": "b", "experiment": "y"}, tmp_path)
    rows = list_runs(tmp_path)
    assert {r["run_id"] for r in rows} == {"a", "b"}


def test_run_dir_is_under_root(tmp_path):
    assert run_dir("rid", tmp_path) == tmp_path / "rid"
