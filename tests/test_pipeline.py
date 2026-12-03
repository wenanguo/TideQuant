import pytest

from tidequant.config import load_config
from tidequant.pipeline import run_pipeline_dry


def test_dry_run_reports_stages():
    cfg = load_config("configs/baseline_lightgbm.yaml")
    plan = run_pipeline_dry(cfg)
    assert "train" in plan and "backtest" in plan


def test_dry_run_backtest_range_matches_real_backtest(tmp_path):
    from tidequant.backtest import backtest_time_range
    from tidequant.runtime import DEFAULT_PROVIDER_URI, init_qlib

    if not (DEFAULT_PROVIDER_URI / "calendars" / "day.txt").exists():
        pytest.skip("本机无 qlib cn_data")
    init_qlib(DEFAULT_PROVIDER_URI, tmp_path / "cache")

    cfg = load_config("configs/baseline_lightgbm.yaml")
    plan = run_pipeline_dry(cfg)
    assert plan["backtest"] == backtest_time_range(cfg)


def test_dry_run_fails_when_provider_missing(tmp_path):
    cfg = load_config("configs/baseline_lightgbm.yaml")
    cfg.data.provider_uri = str(tmp_path / "missing")
    with pytest.raises(FileNotFoundError):
        run_pipeline_dry(cfg)
