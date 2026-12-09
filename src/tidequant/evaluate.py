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


def _rankdata(values: np.ndarray) -> np.ndarray:
    """平均秩（与 scipy.stats.rankdata 一致，避免额外依赖）。"""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    ranks[order] = np.arange(1, len(values) + 1, dtype=float)
    sorted_values = values[order]
    i = 0
    while i < len(sorted_values):
        j = i
        while j + 1 < len(sorted_values) and sorted_values[j + 1] == sorted_values[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = (i + j + 2) / 2
        i = j + 1
    return ranks


def _rank_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman（秩）相关：对极值不敏感，反映**排序能力**而非线性关系。

    Pearson IC 可能被少数极端收益拉高，掩盖「高分组其实不赚钱」的情况
    （2020 年的样本外检验就出现过：Pearson IC +0.082，但 Q5 的平均收益 ≈ 0）。
    """
    if len(x) < 3:
        return float("nan")
    x_r, y_r = _rankdata(x), _rankdata(y)
    if np.std(x_r) == 0 or np.std(y_r) == 0:
        return float("nan")
    return float(np.corrcoef(x_r, y_r)[0, 1])


def ic_series(pred: pd.Series, label: pd.Series, method: str = "pearson") -> pd.Series:
    """逐日横截面相关系数（IC 序列）。

    ``method="pearson"``（默认）或 ``"rank"``（Spearman 秩相关）。
    """
    joined = align_pred_label(pred, label)
    if joined.empty:
        return pd.Series(dtype=float, name="ic")
    corr_fn = _rank_corr if method == "rank" else _pearson
    values = []
    for _, group in joined.groupby(level="datetime"):
        values.append(corr_fn(group["pred"].to_numpy(dtype=float), group["label"].to_numpy(dtype=float)))
    result = pd.Series(
        values, index=pd.Index(sorted(joined.index.get_level_values("datetime").unique()), name="datetime")
    )
    result.name = "ic"
    return result


def ic_by_horizon(pred: pd.Series, forward_returns: dict[int, pd.Series]) -> dict[int, dict[str, Any]]:
    """IC 衰减：同一份预测对不同持有期的前视收益分别算 IC。

    持有期 h 的前视收益 = close[t+1+h] / close[t+1] - 1（以 t 日收盘后的信号、
    t+1 日收盘建仓）。h=1 就是日常用的“次日收益”。
    """
    out: dict[int, dict[str, Any]] = {}
    for horizon, forward in forward_returns.items():
        metrics = signal_metrics(pred, forward)
        out[int(horizon)] = {
            "ic_mean": metrics["ic_mean"],
            "ic_std": metrics["ic_std"],
            "icir": metrics["icir"],
            "n_days": metrics["n_days"],
            "n_valid_days": metrics.get("n_valid_days", metrics["n_days"]),
        }
    return out


def signal_metrics(pred: pd.Series, label: pd.Series) -> dict[str, Any]:
    """信号层指标：IC 均值/标准差/ICIR 与天数。

    ``n_days`` 是评估过的交易日数，``n_valid_days`` 是 IC 可定义（样本足够且
    非恒定）的天数。两者的区别很重要：常数预测序列下所有 IC 都是 NaN。
    """
    ic = ic_series(pred, label)
    ic_rank = ic_series(pred, label, method="rank")
    valid = ic.dropna()
    metrics: dict[str, Any] = {
        "ic_mean": None,
        "ic_std": None,
        "icir": None,
        "n_days": int(len(ic)),
        "n_valid_days": int(len(valid)),
    }
    # 秩相关（Spearman）：对极值不敏感，更能反映排序能力
    rank_valid = ic_rank.dropna()
    metrics["ic_rank_mean"] = float(rank_valid.mean()) if len(rank_valid) else None
    metrics["ic_rank_ir"] = (
        float(rank_valid.mean() / rank_valid.std(ddof=1)) if len(rank_valid) > 1 and rank_valid.std(ddof=1) else None
    )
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


def _net_returns(report_normal: pd.DataFrame) -> pd.Series:
    """真实账户净值的日收益（含交易成本）。

    qlib 的 ``report_normal['return']`` 是**成本前**口径：它把成本加回了收益
    （``return = (earning + cost) / last_account``）。账户净值 ``account`` 才是
    含交易成本的真值，所以净口径的指标一律从 ``account`` 推导。
    """
    account = report_normal["account"].astype(float)
    return account.pct_change().dropna()


def _compound_drawdown(series: pd.Series) -> float:
    """按净值曲线算复利口径的最大回撤（比 qlib 的 sum 近似更贴近真实体验）。"""
    curve = series / series.iloc[0]
    return float((curve / curve.cummax() - 1).min())


def portfolio_metrics(report_normal: pd.DataFrame) -> dict[str, Any]:
    """组合层指标。

    - ``annualized_return`` / ``information_ratio`` / ``max_drawdown`` 是**净口径**
      （真实账户净值，含交易成本）—— 这才是能拿来预期的数字；
    - ``gross_*`` 是 qlib 的成本前口径（``report_normal['return']``）；
    - ``excess_*`` 是相对基准的超额（净口径）。
    """
    from qlib.contrib.evaluate import risk_analysis

    net_returns = _net_returns(report_normal)
    metrics = summarize_risk(risk_analysis(net_returns, freq="day"))
    metrics["max_drawdown"] = _compound_drawdown(report_normal["account"].astype(float))

    gross_returns = report_normal["return"].astype(float)
    gross = summarize_risk(risk_analysis(gross_returns, freq="day"))
    metrics["gross_annualized_return"] = gross["annualized_return"]
    metrics["gross_information_ratio"] = gross["information_ratio"]
    metrics["gross_max_drawdown"] = gross["max_drawdown"]

    if "bench" in report_normal.columns:
        bench = report_normal["bench"].astype(float)
        aligned_bench = bench.reindex(net_returns.index).fillna(0.0)
        excess_returns = net_returns - aligned_bench
        excess = summarize_risk(risk_analysis(excess_returns, freq="day"))
        metrics["excess_annualized_return"] = excess["annualized_return"]
        metrics["excess_information_ratio"] = excess["information_ratio"]
    if "turnover" in report_normal.columns:
        metrics["avg_turnover"] = float(report_normal["turnover"].astype(float).mean())
    return metrics
