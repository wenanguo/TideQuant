import numpy as np
import pandas as pd
import pytest

from tidequant.analysis import turnover_attribution


def _report(n_days=250, beta=1.0, alpha_daily=0.0002, cost_daily=0.0001, bench_daily=0.0003, seed=0):
    """构造一份合成组合日报：净收益 = beta×基准 + alpha − 成本。"""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-02", periods=n_days, freq="B")
    bench = bench_daily + rng.normal(scale=0.01, size=n_days)
    gross = beta * bench + alpha_daily
    net = gross - cost_daily
    account = 1e9 * np.cumprod(1 + net)
    return pd.DataFrame(
        {
            "account": account,
            "return": gross,  # qlib 口径：成本前
            "bench": bench,
            "turnover": np.full(n_days, 0.3),
            "cost": np.full(n_days, cost_daily),
        },
        index=idx,
    )


def test_attribution_splits_market_and_selection():
    out = turnover_attribution(_report())
    # 市场贡献 ≈ beta × 基准年均
    assert out["beta"] == pytest.approx(1.0, abs=0.25)
    assert out["market_contribution_annualized"] > 0
    # 选股贡献是**净**残差（已扣成本）：(alpha - cost) × 252
    assert out["selection_contribution_annualized"] == pytest.approx(0.0001 * 238, rel=0.15)
    # 成本拖累 ≈ 成本日均 × 252
    assert out["cost_drag_annualized"] == pytest.approx(0.0001 * 238, rel=0.15)
    # 三块相加 ≈ 毛收益
    total = (
        out["market_contribution_annualized"] + out["selection_contribution_annualized"] + out["cost_drag_annualized"]
    )
    assert total == pytest.approx(out["gross_annualized"], rel=0.05)


def test_attribution_net_equals_gross_minus_cost():
    out = turnover_attribution(_report())
    assert out["net_annualized"] == pytest.approx(out["gross_annualized"] - out["cost_drag_annualized"], rel=1e-6)


def test_attribution_reports_cost_share_and_headroom():
    out = turnover_attribution(_report())
    assert 0.0 < out["cost_share_of_gross"] < 1.0
    # 额外成本余量：当前假设之上还能多付多少成本，净 alpha 才归零
    assert out["extra_cost_headroom"] > 0


def test_attribution_uses_qlib_annualization_factor():
    """年化因子必须与 qlib risk_analysis 一致（238），否则与 summary.json 对不上。"""
    frame = _report()
    out = turnover_attribution(frame)
    # 实现里与净收益对齐时会丢掉第一行（pct_change 的 NaN）
    expected = frame["return"].iloc[1:].mean() * 238
    assert out["gross_annualized"] == pytest.approx(expected, rel=1e-9)


def test_attribution_reports_turnover():
    out = turnover_attribution(_report())
    assert out["avg_daily_turnover"] == pytest.approx(0.3, rel=1e-6)


def test_attribution_handles_missing_bench():
    """没有基准时无法拆分市场/选股，但毛/净/成本仍应给出。"""
    frame = _report().drop(columns=["bench"])
    out = turnover_attribution(frame)
    assert out["market_contribution_annualized"] is None
    assert out["selection_contribution_annualized"] is None
    assert out["gross_annualized"] is not None
    assert out["cost_drag_annualized"] is not None
