"""组合 beta 的 point-in-time 估计与目标权重求解。

用途：回答「组合的亏损里有多少是 beta 拖累」这个问题，并给出可执行的对策
（按 beta 给权重，而不是等权）。

两个关键约束：

1. **无前视**：决策日 T 只能用 T-1 及更早的收益来估计 beta，
   因此滚动统计一律 ``shift(1)``；
2. **约束可解**：A 股几乎全是正 beta，**纯多头组合做不到 beta = 0**。
   组合 beta 的可行区间是 ``[min(beta_i), max(beta_i)]``（等权或集中都落在其中），
   所以求解器在目标不可达时返回**最接近的可行解**，而不是报错。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def rolling_betas(prices: pd.DataFrame, benchmark: pd.Series, window: int = 120) -> pd.DataFrame:
    """估计每只标的相对基准的滚动 beta（point-in-time）。

    参数
    ----
    prices : DataFrame
        索引为日期、列为标的的**收盘价**矩阵（复权价即可）。
    benchmark : Series
        基准的收盘价序列，索引与 ``prices`` 对齐。
    window : int
        回归窗口（交易日）。

    返回
    ----
    DataFrame
        与 ``prices`` 同形状的 beta 矩阵；第 T 行的值只用到了 T-1 及之前的收益。
    """
    if window < 20:
        raise ValueError(f"beta 窗口至少 20 个交易日，收到 {window}")
    returns = prices.pct_change()
    bench = benchmark.reindex(prices.index).pct_change()
    bench_var = bench.rolling(window).var()
    cov = returns.rolling(window).cov(bench)
    beta = cov.div(bench_var, axis=0)
    # ⚠ point-in-time：决策日 T 只允许看到 T-1 及之前的信息
    return beta.shift(1)


@dataclass
class WeightSolution:
    """权重求解结果。"""

    weights: np.ndarray
    achieved_beta: float
    target_beta: float
    feasible: bool

    @property
    def gap(self) -> float:
        """与目标 beta 的差距。"""
        return self.achieved_beta - self.target_beta


def solve_target_weights(
    betas: np.ndarray,
    target_beta: float,
    equal_weight: bool = True,
    max_iter: int = 50,
    tol: float = 1e-8,
) -> WeightSolution:
    """求满足目标组合 beta 的权重。

    目标：在 ``sum(w) = 1``（全部仓位）、``w >= 0`` 的约束下，
    让 ``beta @ w`` 尽量接近 ``target_beta``，同时尽量贴近等权（或用户给定）权重。

    做法：带两个等式约束（权重和、组合 beta）的最小二乘闭式解 + 负权重裁剪迭代
    （投影梯度式的交替求解）。目标不可达时返回最接近的可行解。
    """
    betas = np.asarray(betas, dtype=float)
    n = betas.size
    if n == 0:
        raise ValueError("betas 不能为空")
    valid = np.isfinite(betas)
    if not valid.any():
        betas = np.ones(n, dtype=float)
        valid = np.ones(n, dtype=bool)
    betas = np.where(valid, betas, float(np.median(betas[valid])))

    base = np.full(n, 1.0 / n) if equal_weight else np.ones(n) / n
    # 等式约束：sum(w) = 1、beta @ w = target
    a_mat = np.vstack([np.ones(n), betas])
    b_vec = np.array([1.0, float(target_beta)])
    gram = a_mat @ a_mat.T
    weights = base.copy()
    feasible = True
    for _ in range(max_iter):
        residual = a_mat @ weights - b_vec
        if np.max(np.abs(residual)) < tol:
            break
        try:
            correction = np.linalg.solve(gram, residual)
        except np.linalg.LinAlgError:
            feasible = False
            break
        weights = weights - a_mat.T @ correction
        weights = np.clip(weights, 0.0, None)
        total = weights.sum()
        if total <= 0:
            weights = base.copy()
            feasible = False
            break
        weights = weights / total
    achieved = float(betas @ weights)
    if abs(achieved - float(target_beta)) > 1e-4:
        feasible = False
    return WeightSolution(
        weights=weights,
        achieved_beta=achieved,
        target_beta=float(target_beta),
        feasible=feasible,
    )


def feasible_beta_range(betas: np.ndarray) -> tuple[float, float]:
    """给出这批标的在纯多头约束下可达到的组合 beta 区间。"""
    betas = np.asarray(betas, dtype=float)
    betas = betas[np.isfinite(betas)]
    if betas.size == 0:
        return (0.0, 0.0)
    return (float(betas.min()), float(betas.max()))
