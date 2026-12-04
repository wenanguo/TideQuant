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


def test_equity_frame_normalizes_account_and_compounds_benchmark():
    from tidequant.report import equity_frame

    idx = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"])
    df = pd.DataFrame(
        {
            "account": [1.0e9, 1.1e9, 1.21e9],
            "value": [0.0, 9.0e8, 1.0e9],  # 持仓市值，不含现金
            "cash": [1.0e9, 2.0e8, 2.1e8],
            "bench": [0.0, 0.01, 0.01],  # 基准的日收益
        },
        index=idx,
    )
    frame = equity_frame(df)
    # 策略净值用总资产归一化（首日 = 1.0），不能用只含持仓市值的 value 列
    assert frame["strategy"].iloc[0] == 1.0
    assert frame["strategy"].iloc[1] == 1.1
    # 基准是日收益，需要累乘成净值
    assert frame["benchmark"].iloc[0] == 1.0
    assert abs(frame["benchmark"].iloc[1] - 1.01) < 1e-9
    assert abs(frame["benchmark"].iloc[2] - 1.0201) < 1e-9


def test_recompute_summary_uses_account_curve():
    import json

    from tidequant.report import recompute_summary

    idx = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"])
    frame = pd.DataFrame(
        {
            "account": [1e9, 1.1e9, 1.22e9],
            "return": [0.0, 0.1, 0.1],
            "bench": [0.0, 0.0, 0.0],
            "turnover": [0.1, 0.1, 0.1],
        },
        index=idx,
    )
    summary = {"run_id": "r", "portfolio": {"annualized_return": 999.0}}
    updated = recompute_summary(summary, frame)
    assert updated["portfolio"]["annualized_return"] != 999.0
    assert updated["portfolio"]["gross_annualized_return"] > 0
