import pytest

from tidequant.config import load_config
from tidequant.pipeline import run_experiment


@pytest.mark.slow
def test_end_to_end_small_window(tmp_path):
    cfg = load_config("configs/baseline_lightgbm.yaml")
    cfg.segments.train = ["2018-01-01", "2018-12-31"]
    cfg.segments.valid = ["2019-01-01", "2019-06-30"]
    cfg.segments.test = ["2019-07-01", "2019-12-31"]
    cfg.strategy.kwargs["topk"] = 10
    cfg.model.kwargs["num_boost_round"] = 20
    res = run_experiment(cfg, root=tmp_path)
    assert res.summary["portfolio"]
    assert (res.run_dir / "summary.json").exists()
    assert (res.run_dir / "equity.png").exists()
