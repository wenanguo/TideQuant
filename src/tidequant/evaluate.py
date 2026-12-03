"""评估指标计算。

本模块的信号层函数（``ic_series`` / ``signal_metrics``）只依赖 pandas/numpy，
不导入 qlib，因此可以独立单测；组合层指标 ``portfolio_metrics`` 内部调用
qlib 的 ``risk_analysis``，qlib 的导入放在函数内部以保持模块可测。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _as_instrument_datetime(series: pd.Series) -> pd.Series:
    """把索引统一成 (instrument, datetime) 顺序。"""
    if isinstance(series.index, pd.MultiIndex) and list(series.index.names) == ["datetime", "instrument"]:
        series = series.copy()
        series.index = series.index.swaplevel(0, 1)
        series.index.names = ["instrument", "datetime"]
    return series


def align_pred_label(pred: pd.Series, label: pd.Series) -> pd.DataFrame:
    """按 (instrument, datetime) 对齐预测值与标签，取索引交集。"""
    pred_a = _as_instrument_datetime(pred)
    label_a = _as_instrument_datetime(label)
    joined = pd.concat([pred_a.rename("pred"), label_a.rename("label")], axis=1, join="inner")
    joined = joined.dropna()
    joined.index.names = ["instrument", "datetime"]
    return joined.sort_index()


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def ic_series(pred: pd.Series, label: pd.Series) -> pd.Series:
    """逐日横截面 Pearson 相关系数（IC 序列）。"""
    joined = align_pred_label(pred, label)
    if joined.empty:
        return pd.Series(dtype=float, name="ic")
    values = []
    for _, group in joined.groupby(level="datetime"):
        values.append(_pearson(group["pred"].to_numpy(dtype=float), group["label"].to_numpy(dtype=float)))
    result = pd.Series(values, index=pd.Index(sorted(joined.index.get_level_values("datetime").unique()), name="datetime"))
    result.name = "ic"
    return result


def signal_metrics(pred: pd.Series, label: pd.Series) -> dict[str, Any]:
    """信号层指标：IC 均值/标准差/ICIR 与有效天数。"""
    ic = ic_series(pred, label)
    valid = ic.dropna()
    if valid.empty:
        return {"ic_mean": None, "ic_std": None, "icir": None, "n_days": int(len(ic))}
    ic_mean = float(valid.mean())
    ic_std = float(valid.std(ddof=1)) if len(valid) > 1 else 0.0
    icir = None
    if ic_std and not np.isnan(ic_std):
        icir = float(ic_mean / ic_std)
    return {"ic_mean": ic_mean, "ic_std": ic_std, "icir": icir, "n_days": int(len(valid))}


def summarize_risk(risk: dict[str, Any]) -> dict[str, Any]:
    """从 risk_analysis 的原始输出里挑出需要的三个指标。"""
    return {
        "annualized_return": float(risk.get("annualized_return", float("nan"))),
        "information_ratio": float(risk.get("information_ratio", float("nan"))),
        "max_drawdown": float(risk.get("max_drawdown", float("nan"))),
    }


def portfolio_metrics(report_normal: pd.DataFrame) -> dict[str, Any]:
    """组合层风险指标（年化收益、信息比率、最大回撤）。"""
    from qlib.contrib.evaluate import risk_analysis

    risk = risk_analysis(report_normal, freq="day")
    return summarize_risk(risk)
