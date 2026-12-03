import pytest

from tidequant.config import load_config
from tidequant.pipeline import run_pipeline_dry


def test_dry_run_reports_stages():
    cfg = load_config("configs/baseline_lightgbm.yaml")
    plan = run_pipeline_dry(cfg)
    assert "train" in plan and "backtest" in plan


def test_dry_run_fails_when_provider_missing(tmp_path):
    cfg = load_config("configs/baseline_lightgbm.yaml")
    cfg.data.provider_uri = str(tmp_path / "missing")
    with pytest.raises(FileNotFoundError):
        run_pipeline_dry(cfg)
