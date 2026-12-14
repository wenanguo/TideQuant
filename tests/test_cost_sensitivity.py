"""成本假设敏感性的测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tidequant.analysis import cost_sensitivity


def _report(n_days: int = 300, rate: float = 0.001, daily_gross: float = 0.0005) -> pd.DataFrame:
    """造一份内部自洽的组合日报。

    换手额固定为资产的 10%，综合费率 ``rate`` ⇒ 每日成本占资产 = 0.1 × rate；
    净日收益 = 毛收益 − 0.1 × rate。
    """
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    turnover_amt = np.full(n_days, 1e8)  # 资产的 10%
    cost_amt = turnover_amt * rate
    net_daily = daily_gross - 0.1 * rate
    account = 1e9 * np.cumprod(np.full(n_days, 1 + net_daily))
    bench = np.full(n_days, 0.0)
    return pd.DataFrame(
        {
            "account": account,
            "return": daily_gross,
            "total_turnover": np.cumsum(turnover_amt),
            "turnover": np.cumsum(turnover_amt) / 1e9,
            "total_cost": np.cumsum(cost_amt),
            "cost": cost_amt / 1e9,
            "bench": bench,
        },
        index=dates,
    )


def test_cost_sensitivity_recovers_cost_rate():
    report = _report()
    out = cost_sensitivity(report)
    assert out["base_cost_rate"] == pytest.approx(0.001, rel=1e-6)


def test_multiplier_one_matches_original_net_return():
    """倍数 = 1 时必须精确还原原始净收益（算术年化口径）。"""
    report = _report()
    out = cost_sensitivity(report)
    row = next(r for r in out["rows"] if r["multiplier"] == 1.0)
    net = report["account"].astype(float).pct_change().dropna()
    assert row["annualized_return"] == pytest.approx(float(net.mean() * 238), rel=1e-6)


def test_higher_cost_lowers_return():
    report = _report()
    out = cost_sensitivity(report)
    rows = {r["multiplier"]: r["annualized_return"] for r in out["rows"]}
    assert rows[0.0] > rows[1.0] > rows[2.0] > rows[3.0]


def test_zero_cost_equals_gross_return():
    report = _report()
    out = cost_sensitivity(report)
    row = next(r for r in out["rows"] if r["multiplier"] == 0.0)
    # 毛收益按**前一日资产**还原，而账户在增长 ⇒ 与固定毛收益有千分之一的差异
    assert row["annualized_return"] == pytest.approx(0.0005 * 238, rel=2e-2)


def test_empty_report_returns_empty():
    assert cost_sensitivity(pd.DataFrame()) == {}


def test_bench_column_is_daily_return():
    """qlib 报告的 bench 是**日收益**（不是累计）—— 用错了会算出离谱的超额。"""
    n_days = 300
    report = _report()
    report["bench"] = np.full(n_days, 0.001)
    out = cost_sensitivity(report)
    row = next(r for r in out["rows"] if r["multiplier"] == 1.0)
    # 净日收益 = 0.0005 - 0.1×0.001 = 0.0004；基准日均 0.001 ⇒ 超额日均 -0.0006
    assert row["excess_annualized"] == pytest.approx(-0.0006 * 238, rel=1e-6)
