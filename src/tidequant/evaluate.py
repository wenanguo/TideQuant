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
    result = pd.Series(
        values, index=pd.Index(sorted(joined.index.get_level_values("datetime").unique()), name="datetime")
    )
    result.name = "ic"
    return result


def signal_metrics(pred: pd.Series, label: pd.Series) -> dict[str, Any]:
    """信号层指标：IC 均值/标准差/ICIR 与天数。

    ``n_days`` 是评估过的交易日数，``n_valid_days`` 是 IC 可定义（样本足够且
    非恒定）的天数。两者的区别很重要：常数预测序列下所有 IC 都是 NaN。
    """
    ic = ic_series(pred, label)
    valid = ic.dropna()
    metrics: dict[str, Any] = {
        "ic_mean": None,
        "ic_std": None,
        "icir": None,
        "n_days": int(len(ic)),
        "n_valid_days": int(len(valid)),
    }
    if valid.empty:
        return metrics
    ic_mean = float(valid.mean())
    ic_std = float(valid.std(ddof=1)) if len(valid) > 1 else 0.0
    metrics["ic_mean"] = ic_mean
    metrics["ic_std"] = ic_std
    if ic_std and not np.isnan(ic_std):
        metrics["icir"] = float(ic_mean / ic_std)
    return metrics


def _scalar(value: Any) -> float:
    """从标量或长度为 1 的 Series 中取出 float。"""
    if isinstance(value, pd.Series):
        value = value.iloc[0]
    return float(value)


def summarize_risk(risk: Any) -> dict[str, Any]:
    """从 risk_analysis 的输出里挑出需要的三个指标。

    risk_analysis 返回的是 index 为指标名、列为 ``risk`` 的 DataFrame。
    """
    if isinstance(risk, pd.DataFrame):
        risk = risk["risk"] if "risk" in risk.columns else risk.iloc[:, 0]
    return {
        "annualized_return": _scalar(risk["annualized_return"]),
        "information_ratio": _scalar(risk["information_ratio"]),
        "max_drawdown": _scalar(risk["max_drawdown"]),
    }


def portfolio_metrics(report_normal: pd.DataFrame) -> dict[str, Any]:
    """组合层风险指标（年化收益、信息比率、最大回撤）。

    ``qlib.contrib.evaluate.risk_analysis`` 接受的是**日收益序列**（Series），
    不是组合日报 DataFrame；同时额外给出相对基准的超额收益指标。
    """
    from qlib.contrib.evaluate import risk_analysis

    returns = report_normal["return"].astype(float)
    metrics = summarize_risk(risk_analysis(returns, freq="day"))
    if "bench" in report_normal.columns:
        excess = returns - report_normal["bench"].astype(float)
        excess_metrics = summarize_risk(risk_analysis(excess, freq="day"))
        metrics["excess_annualized_return"] = excess_metrics["annualized_return"]
        metrics["excess_information_ratio"] = excess_metrics["information_ratio"]
    return metrics
