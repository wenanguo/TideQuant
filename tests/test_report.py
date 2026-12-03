import json

import pandas as pd

from tidequant.config import load_config
from tidequant.report import build_summary, write_run_artifacts


def _report():
    idx = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"])
    return pd.DataFrame(
        {
            "account": [1e9, 1.01e9, 1.02e9],
            "return": [0.0, 0.01, 0.0099],
            "value": [1e9, 1.01e9, 1.02e9],
            "bench": [1e9, 1.005e9, 1.011e9],
        },
        index=idx,
    )


def test_build_summary_has_required_keys():
    cfg = load_config("configs/baseline_lightgbm.yaml")
    s = build_summary(
        cfg,
        "rid",
        {"annualized_return": 0.1, "information_ratio": 0.5, "max_drawdown": -0.2},
        {"ic_mean": 0.03, "ic_std": 0.1, "icir": 0.3, "n_days": 100},
    )
    for key in ["run_id", "experiment", "created_at", "qlib_version", "segments", "portfolio", "signal", "config"]:
        assert key in s


def test_write_run_artifacts_creates_all_files(tmp_path):
    cfg = load_config("configs/baseline_lightgbm.yaml")
    summary = build_summary(cfg, "rid", {}, {})
    ic = pd.Series([0.01, -0.02, 0.03], index=pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"]))
    write_run_artifacts(tmp_path, summary, cfg, _report(), pd.DataFrame({"stock": ["SH600000"]}), ic)
    for name in ["config.yaml", "summary.json", "report_normal.csv", "positions.csv", "equity.png", "ic.png"]:
        assert (tmp_path / name).exists(), name
    data = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert data["run_id"] == "rid"
