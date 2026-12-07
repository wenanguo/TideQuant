import numpy as np
import pandas as pd

from tidequant.analysis import layered_returns, quantile_group_stats


def _frame(n_days=40, n_inst=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_days):
        day = pd.Timestamp("2020-01-02") + pd.Timedelta(days=d)
        for i in range(n_inst):
            rows.append((f"SH{600000 + i}", day))
    idx = pd.MultiIndex.from_tuples(rows, names=["instrument", "datetime"])
    pred = pd.Series(rng.normal(size=len(idx)), index=idx)
    # 前视收益与预测值完全正相关 → 分层必然单调
    forward = pred * 0.01 + rng.normal(scale=0.001, size=len(idx))
    return pred, forward


def test_layered_returns_has_one_column_per_quantile():
    pred, forward = _frame()
    layers = layered_returns(pred, forward, n_quantiles=5)
    assert list(layers.columns) == ["Q1", "Q2", "Q3", "Q4", "Q5"]
    assert len(layers) == 40


def test_layered_returns_are_monotonic_when_signal_is_predictive():
    pred, forward = _frame()
    layers = layered_returns(pred, forward, n_quantiles=5)
    means = layers.mean()
    assert means["Q5"] > means["Q4"] > means["Q3"] > means["Q2"] > means["Q1"]
    assert (layers["Q5"] > layers["Q1"]).mean() > 0.9


def test_layered_returns_are_flat_when_signal_is_random():
    """随机信号下多空价差不显著（均值落在 2 倍标准差内）。"""
    rng = np.random.default_rng(7)
    pred, _ = _frame()
    forward = pd.Series(rng.normal(scale=0.01, size=len(pred)), index=pred.index)
    layers = layered_returns(pred, forward, n_quantiles=5)
    spread = (layers["Q5"] - layers["Q1"]).dropna()
    assert abs(spread.mean()) < 2 * spread.std(ddof=1)


def test_quantile_group_stats_reports_spread_and_monotonicity():
    pred, forward = _frame()
    layers = layered_returns(pred, forward, n_quantiles=5)
    stats = quantile_group_stats(layers)
    assert stats["spread_mean"] > 0
    assert 0.0 <= stats["monotonicity"] <= 1.0
    assert stats["monotonicity"] > 0.9
    assert set(stats["group_means"]) == {"Q1", "Q2", "Q3", "Q4", "Q5"}


def test_predictions_round_trip_keeps_datetime_aligned(tmp_path):
    """存档再读回的预测值，datetime 必须仍是时间类型（否则无法与行情对齐）。"""
    from tidequant.report import load_predictions, write_predictions

    pred, _ = _frame(n_days=5, n_inst=10)
    write_predictions(tmp_path, pred)
    loaded = load_predictions(tmp_path)
    assert loaded.index.get_level_values("datetime").dtype.kind == "M"
    assert len(loaded) == len(pred)


def test_layered_returns_handles_qlib_index_order():
    """qlib 的 model.predict 返回 (datetime, instrument)，D.features 返回 (instrument, datetime)。

    两者必须能对齐 —— 否则分层结果会是空的。
    """
    pred, forward = _frame()
    pred_qlib = pred.copy()
    pred_qlib.index = pred_qlib.index.swaplevel(0, 1)
    pred_qlib.index.names = ["datetime", "instrument"]

    layers = layered_returns(pred_qlib, forward, n_quantiles=5)
    assert len(layers) == 40
    assert layers["Q5"].mean() > layers["Q1"].mean()
