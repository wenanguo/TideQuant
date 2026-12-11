"""beta 估计与目标权重求解的测试。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tidequant.beta import feasible_beta_range, rolling_betas, solve_target_weights


def _prices(n_days: int = 300, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    bench_ret = rng.normal(0.0005, 0.012, n_days)
    bench = pd.Series(100 * np.cumprod(1 + bench_ret), index=dates)
    frames = {}
    for i, beta in enumerate([0.5, 1.0, 1.5]):
        noise = rng.normal(0, 0.008, n_days)
        ret = beta * bench_ret + noise
        frames[f"SH60000{i}"] = pd.Series(10 * np.cumprod(1 + ret), index=dates)
    return pd.DataFrame(frames), bench


def test_rolling_beta_recovers_known_betas():
    prices, bench = _prices()
    betas = rolling_betas(prices, bench, window=120)
    last = betas.iloc[-1]
    assert last["SH600000"] == pytest.approx(0.5, abs=0.15)
    assert last["SH600001"] == pytest.approx(1.0, abs=0.15)
    assert last["SH600002"] == pytest.approx(1.5, abs=0.15)


def test_rolling_beta_is_point_in_time():
    """T 日的 beta 只能用到 T-1 及之前的收益 —— 改动 T 日当天的价格不应影响 T 日的 beta。"""
    prices, bench = _prices()
    betas = rolling_betas(prices, bench, window=60)
    changed = prices.copy()
    changed.iloc[-1] *= 1.5  # 改动最后一天（= 最后一个收益）
    betas2 = rolling_betas(changed, bench, window=60)
    pd.testing.assert_series_equal(betas.iloc[-1], betas2.iloc[-1])


def test_rolling_beta_rejects_short_window():
    prices, bench = _prices()
    with pytest.raises(ValueError):
        rolling_betas(prices, bench, window=10)


def test_solve_weights_hits_target_beta():
    betas = np.array([0.4, 0.6, 0.8, 1.0, 1.2])
    solution = solve_target_weights(betas, 0.7)
    assert solution.feasible
    assert solution.achieved_beta == pytest.approx(0.7, abs=1e-3)
    assert solution.weights.sum() == pytest.approx(1.0, abs=1e-6)
    assert (solution.weights >= 0).all()


def test_solve_weights_is_near_equal_when_target_is_mean():
    betas = np.array([0.9, 1.0, 1.1, 1.0, 1.0])
    solution = solve_target_weights(betas, float(betas.mean()))
    np.testing.assert_allclose(solution.weights, np.full(5, 0.2), atol=1e-3)


def test_solve_weights_reports_infeasible_target():
    """目标 beta 低于所有标的的 beta ⇒ 不可达，返回最接近的可行解且标记不可行。"""
    betas = np.array([1.2, 1.5, 1.8])
    solution = solve_target_weights(betas, 0.0)
    assert not solution.feasible
    assert solution.achieved_beta >= float(betas.min()) - 1e-6
    assert solution.weights.sum() == pytest.approx(1.0, abs=1e-6)


def test_feasible_beta_range():
    lo, hi = feasible_beta_range(np.array([0.5, 1.0, 1.5]))
    assert (lo, hi) == (0.5, 1.5)


def test_prediction_symbols_handles_both_index_orders():
    """预测 index 可能是 (instrument, datetime) 或 (datetime, instrument)。

    注意 ``MultiIndex.from_product`` 的 names 是**按位置**赋的，所以两种顺序
    都要同时交换内容与名字（否则名字与内容对不上）。
    """
    from tidequant.backtest import _prediction_symbols

    dates = pd.to_datetime(["2022-01-04", "2022-01-05"])
    codes = ["SH600000", "SZ000001"]
    inst = pd.MultiIndex.from_product([codes, dates], names=["instrument", "datetime"])
    assert _prediction_symbols(pd.Series(range(4), index=inst)) == ["SH600000", "SZ000001"]

    inst2 = pd.MultiIndex.from_product([dates, codes], names=["datetime", "instrument"])
    assert _prediction_symbols(pd.Series(range(4), index=inst2)) == ["SH600000", "SZ000001"]


def test_beta_target_strategy_is_configurable():
    """策略应接受 betas / target_beta / risk_degree，并拒绝非法仓位。"""
    from tidequant.strategy import BetaTargetStrategy

    betas = pd.DataFrame({"SH600000": [1.0], "SH600001": [0.5]}, index=pd.to_datetime(["2022-01-04"]))
    signal = pd.Series([0.1, 0.2], index=pd.Index(["SH600000", "SH600001"], name="instrument"))
    strategy = BetaTargetStrategy(betas=betas, target_beta=0.8, topk=2, signal=signal)
    assert strategy.target_beta == 0.8
    with pytest.raises(ValueError):
        BetaTargetStrategy(betas=betas, risk_degree=1.5, topk=2, signal=signal)


def test_solve_weights_respects_max_weight_cap():
    """单票权重上限：防止目标不可达时权重全压到最低 beta 的几只票上。"""
    betas = np.linspace(1.2, 2.2, 20)
    solution = solve_target_weights(betas, 0.0, max_weight=0.10)
    assert solution.weights.max() <= 0.10 + 1e-6
    assert solution.weights.sum() == pytest.approx(1.0, abs=1e-6)
    # 不加上限时权重会向低 beta 标的集中（上限能拦住这种集中）
    uncapped = solve_target_weights(betas, 0.0)
    assert uncapped.weights.max() > solution.weights.max() + 1e-6


def test_solve_weights_cap_too_small_falls_back_to_equal():
    betas = np.array([1.0, 1.1, 1.2])
    solution = solve_target_weights(betas, 0.5, max_weight=0.1)
    np.testing.assert_allclose(solution.weights, np.full(3, 1 / 3), atol=1e-6)


def test_solve_weights_with_cap_still_hits_reachable_target():
    betas = np.array([0.6, 0.8, 1.0, 1.2, 1.4])
    solution = solve_target_weights(betas, 1.0, max_weight=0.30)
    assert solution.feasible
    assert solution.achieved_beta == pytest.approx(1.0, abs=1e-3)
    assert solution.weights.max() <= 0.30 + 1e-6
