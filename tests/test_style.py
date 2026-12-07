import numpy as np
import pandas as pd
import pytest

from tidequant.analysis import neutralize_signal, style_analysis


def _frame(n_days=40, n_inst=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_days):
        day = pd.Timestamp("2020-01-02") + pd.Timedelta(days=d)
        for i in range(n_inst):
            rows.append((f"SH{600000 + i}", day))
    idx = pd.MultiIndex.from_tuples(rows, names=["instrument", "datetime"])
    return idx, rng


def test_neutralize_removes_style_exposure():
    """信号完全等于某个风格时，中性化后残差应几乎为 0。"""
    idx, rng = _frame()
    style = pd.Series(rng.normal(size=len(idx)), index=idx)
    signal = style * 2 + 0.001
    residual = neutralize_signal(signal, {"size": style})
    assert float(residual.abs().max()) < 1e-9


def test_style_analysis_detects_pure_style_signal():
    """信号 = 风格时，中性化后的 IC 应为 0（信号完全被风格解释）。"""
    idx, rng = _frame()
    style = pd.Series(rng.normal(size=len(idx)), index=idx)
    signal = style.copy()
    forward = style * 0.01 + pd.Series(rng.normal(scale=0.001, size=len(idx)), index=idx)

    out = style_analysis(signal, forward, {"size": style})
    assert abs(out["ic_raw"]) > 0.5
    assert abs(out["ic_neutral"]) < 0.05
    assert out["ic_retention"] < 0.1
    # 信号几乎完全被风格解释
    assert out["signal_style_r2_mean"] > 0.99


def test_style_analysis_keeps_independent_signal():
    """信号与风格无关时，中性化后的 IC 应基本保留。"""
    idx, rng = _frame()
    style = pd.Series(rng.normal(size=len(idx)), index=idx)
    signal = pd.Series(rng.normal(size=len(idx)), index=idx)
    forward = signal * 0.01 + pd.Series(rng.normal(scale=0.001, size=len(idx)), index=idx)

    out = style_analysis(signal, forward, {"size": style})
    assert abs(out["ic_raw"]) > 0.5
    assert abs(out["ic_neutral"]) > 0.3
    assert out["ic_retention"] > 0.6


def test_style_analysis_reports_style_ics_and_r2():
    idx, rng = _frame()
    style = pd.Series(rng.normal(size=len(idx)), index=idx)
    signal = pd.Series(rng.normal(size=len(idx)), index=idx)
    forward = style * 0.01 + pd.Series(rng.normal(scale=0.001, size=len(idx)), index=idx)

    out = style_analysis(signal, forward, {"size": style})
    assert "size" in out["style_ics"]
    assert abs(out["style_ics"]["size"]) > 0.5
    assert 0.0 <= out["style_r2_mean"] <= 1.0


def test_style_analysis_requires_styles():
    idx, rng = _frame()
    signal = pd.Series(rng.normal(size=len(idx)), index=idx)
    forward = pd.Series(rng.normal(size=len(idx)), index=idx)
    with pytest.raises(ValueError):
        style_analysis(signal, forward, {})


def test_style_analysis_aligns_by_index_not_position():
    """pred 与 forward 的行序可能不同 —— 必须按索引对齐，不能按位置取行。"""
    idx, rng = _frame()
    signal = pd.Series(rng.normal(size=len(idx)), index=idx)
    forward = pd.Series(signal.to_numpy() * 0.01, index=idx)
    # 打乱 forward 的行序
    shuffled = forward.sample(frac=1.0, random_state=3)
    out = style_analysis(signal, shuffled, {"size": signal})
    assert out["ic_raw"] > 0.9
