"""组合策略构造。

除封装 qlib 的策略配置外，还提供 :class:`PeriodicTopkStrategy` —— 按固定周期
整体重排的 TopK 策略。

为什么需要它：IC 衰减分析显示本项目信号的预测力在 **3–4 个交易日**达到峰值，
而 qlib 的 ``TopkDropoutStrategy`` 是**每日**调仓（每天换掉 n_drop 只）。每日
部分换仓会让持仓年龄呈几何分布（0–∞ 天），即同时持有一堆 1 天仓和一堆 20 天仓 ——
而 IC 衰减告诉我们 20 天仓几乎已经没有预测力。按周期整体重排能让**持仓年龄与
信号的有效期对齐**，并把换手率从「每日部分换」降到「每 K 天全换」。
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from qlib.backtest.decision import TradeDecisionWO
from qlib.contrib.strategy import TopkDropoutStrategy

from tidequant.config import ExperimentConfig


def build_strategy_config(cfg: ExperimentConfig, pred: pd.Series) -> dict[str, Any]:
    """构造 qlib 策略配置，把预测信号注入策略 kwargs。"""
    return {
        "class": cfg.strategy.class_,
        "module_path": cfg.strategy.module_path,
        "kwargs": {**cfg.strategy.kwargs, "signal": pred},
    }


def build_periodic_strategy_config(
    cfg: ExperimentConfig,
    pred: pd.Series,
    period: int,
) -> dict[str, Any]:
    """构造按周期重排的策略配置（覆盖 class / module_path / period）。"""
    kwargs = {**cfg.strategy.kwargs, "signal": pred, "period": period}
    return {
        "class": "PeriodicTopkStrategy",
        "module_path": "tidequant.strategy",
        "kwargs": kwargs,
    }


class PeriodicTopkStrategy(TopkDropoutStrategy):
    """按固定周期整体重排的 TopK 策略。

    每 ``period`` 个交易日重排一次（卖出所有持仓、买入当时信号最好的 ``topk`` 只），
    其余交易日不交易。这样持仓年龄集中在 ``period`` 天附近，与信号的有效期对齐，
    同时换手率从「每日换 n_drop/topk」变成「每 period 天换 100%」。

    建议配合 ``n_drop == topk`` 使用（整体重排）。
    """

    def __init__(self, *, period: int = 1, **kwargs: Any) -> None:
        # 周期重排 = 整体重排：卖出全部持仓、买入当时最好的 topk 只，
        # 因此 n_drop 固定等于 topk（调用方不必两者都填）。
        if "topk" in kwargs:
            kwargs["n_drop"] = kwargs["topk"]
        super().__init__(**kwargs)
        if period < 1:
            raise ValueError(f"period 必须 >= 1，收到 {period}")
        self.period = int(period)

    def should_rebalance(self, trade_step: int) -> bool:
        """该交易步是否重排（每 period 步一次）。"""
        return trade_step % self.period == 0

    def generate_trade_decision(self, execute_result: Any = None) -> Any:
        trade_step = self.trade_calendar.get_trade_step()
        if not self.should_rebalance(trade_step):
            return TradeDecisionWO([], self)
        return super().generate_trade_decision(execute_result)
