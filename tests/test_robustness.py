import pytest

from tidequant.config import WalkForwardConfig
from tidequant.robustness import generate_windows, resolve_windows


def test_generate_windows_walks_forward():
    wf = WalkForwardConfig(
        start="2008-01-01",
        train_years=5,
        valid_years=1,
        test_years=1,
        step_years=1,
        end="2014-12-31",
    )
    windows = generate_windows(wf)
    assert windows[0]["train"] == ["2008-01-01", "2012-12-31"]
    assert windows[0]["valid"] == ["2013-01-01", "2013-12-31"]
    assert windows[0]["test"] == ["2014-01-01", "2014-12-31"]
    assert len(windows) == 1


def test_generate_windows_multiple_and_non_overlapping():
    wf = WalkForwardConfig(
        start="2008-01-01",
        train_years=3,
        valid_years=1,
        test_years=1,
        step_years=1,
        end="2016-12-31",
    )
    windows = generate_windows(wf)
    assert len(windows) > 1
    tests = [w["test"] for w in windows]
    for earlier, later in zip(tests, tests[1:], strict=False):
        assert earlier[1] < later[0]


def test_generate_windows_stops_at_end():
    wf = WalkForwardConfig(
        start="2008-01-01",
        train_years=3,
        valid_years=1,
        test_years=1,
        step_years=1,
        end="2012-12-31",
    )
    for w in generate_windows(wf):
        assert w["test"][1] <= "2012-12-31"


def test_resolve_windows_prefers_explicit_list(tmp_path):
    from tidequant.config import load_config

    p = tmp_path / "r.yaml"
    p.write_text(
        "experiment:\n  name: x\nrobust:\n  windows:\n"
        "    - train: ['2010-01-01', '2014-12-31']\n"
        "      valid: ['2015-01-01', '2015-12-31']\n"
        "      test: ['2016-01-01', '2016-12-31']\n",
        encoding="utf-8",
    )
    cfg = load_config(p)
    windows = resolve_windows(cfg)
    assert len(windows) == 1
    assert windows[0]["test"] == ["2016-01-01", "2016-12-31"]


def test_resolve_windows_requires_config():
    from tidequant.config import ExperimentConfig

    cfg = ExperimentConfig(experiment={"name": "x"})
    with pytest.raises(ValueError):
        resolve_windows(cfg)
