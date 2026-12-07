"""信号分层分析（quantile / layered backtest）。

把每天的股票按预测值从低到高分成 N 组，看各组的平均前视收益是否**单调**：

- 单调 → 信号是一个真实的多空排序信号，可以据此构建组合；
- 不单调 → 信号的预测力集中在个别标的或个别时段，不可靠。

这是因子研究里的标准体检手段，比「看 IC 曲线」更直观：IC 是平均意义上的，
分层能暴露「只有最极端的一组有效」或者「中间几组反向」的情况。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def normalize_index(series: pd.Series) -> pd.Series:
    """把索引统一成 (instrument, datetime)。

    qlib 内部的 ``model.predict`` 返回 **(datetime, instrument)**，
    而 ``D.features`` 返回 **(instrument, datetime)** —— 两者直接对齐会得到空集。
    """
    if isinstance(series.index, pd.MultiIndex) and list(series.index.names) == ["datetime", "instrument"]:
        series = series.copy()
        series.index = series.index.swaplevel(0, 1)
        series.index.names = ["instrument", "datetime"]
    return series


def assign_quantiles(pred: pd.Series, n_quantiles: int = 5) -> pd.Series:
    """逐日按预测值分组，返回组标签（Q1 最低 → Qn 最高）。

    用向量化实现（组内排名 → 按名次切分），避免 groupby.apply 的索引/排序坑。
    """
    if n_quantiles < 2:
        raise ValueError(f"分组数必须 >= 2，收到 {n_quantiles}")
    if pred.index.nlevels != 2:
        raise ValueError("预测值必须是 (instrument, datetime) 两级索引")

    by_day = pred.groupby(level="datetime")
    ranks = by_day.rank(method="first")
    counts = by_day.transform("size").astype(float)
    scaled = ranks / counts * n_quantiles
    groups = scaled.apply(lambda value: min(n_quantiles, int(value) + 1)).astype(int)
    groups.name = "group"
    return groups


def layered_returns(pred: pd.Series, forward: pd.Series, n_quantiles: int = 5) -> pd.DataFrame:
    """逐日各分组的平均前视收益。

    返回按日期索引、列为 ``Q1..Qn`` 的 DataFrame。
    """
    labels = assign_quantiles(pred, n_quantiles)
    pred = normalize_index(pred)
    forward = normalize_index(forward)
    labels = normalize_index(labels)
    joined = pd.DataFrame({"pred": pred, "forward": forward, "group": labels}).dropna()
    if joined.empty:
        return pd.DataFrame(columns=[f"Q{i}" for i in range(1, n_quantiles + 1)])
    joined["group"] = joined["group"].astype(int)
    grouped = joined.groupby(["datetime", "group"])["forward"].mean().unstack("group")
    grouped = grouped.reindex(columns=range(1, n_quantiles + 1))
    grouped.columns = [f"Q{i}" for i in range(1, n_quantiles + 1)]
    return grouped.sort_index()


def quantile_group_stats(layers: pd.DataFrame) -> dict[str, Any]:
    """分层统计：各组均值、多空价差、单调性与胜率。"""
    if layers.empty:
        return {
            "group_means": {},
            "spread_mean": None,
            "spread_std": None,
            "spread_ir": None,
            "monotonicity": None,
            "top_bottom_win_rate": None,
            "n_days": 0,
        }

    group_means = {col: float(layers[col].mean()) for col in layers.columns}
    spread = layers[layers.columns[-1]] - layers[layers.columns[0]]
    spread = spread.dropna()
    spread_mean = float(spread.mean()) if len(spread) else None
    spread_std = float(spread.std(ddof=1)) if len(spread) > 1 else 0.0
    spread_ir = (spread_mean / spread_std * np.sqrt(238)) if (spread_mean is not None and spread_std) else None

    # 单调性：逐日检查各组收益是否随组号递增，统计满足的比例
    diffs = layers.diff(axis=1).iloc[:, 1:]
    if diffs.empty:
        monotonicity = None
    else:
        per_day = (diffs > 0).all(axis=1)
        monotonicity = float(per_day.mean())

    return {
        "group_means": group_means,
        "spread_mean": spread_mean,
        "spread_std": spread_std,
        "spread_ir": spread_ir,
        "monotonicity": monotonicity,
        "top_bottom_win_rate": float((spread > 0).mean()) if len(spread) else None,
        "n_days": int(len(layers)),
    }
