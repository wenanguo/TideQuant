"""带排名缓冲的 TopK 策略：降低换手率。

动机：本项目基线（``TopkDropoutStrategy``，topk=20 / n_drop=5）的日均换手约 46%，
交易成本吃掉毛收益的 43.7% —— 换手是成本失控的根源。

``BufferedTopkStrategy`` 的做法：给持仓一个**排名缓冲带**。只有当某只持仓的
信号排名跌出 ``top(k + buffer)`` 时才卖出，否则继续持有。于是：

- buffer=0 时行为与普通 TopK 一致（持仓跌出 top-k 即换）；
- buffer 越大，换手越低，但持仓可能包含排名较差的标的（牺牲一部分 alpha）。

这是一个用「少量 alpha」换「大量成本」的显式权衡，交由净口径的检验来评判。
"""

from __future__ import annotations

import copy
from typing import Any

import pandas as pd
from qlib.backtest.decision import Order, OrderDir, TradeDecisionWO
from qlib.contrib.strategy import TopkDropoutStrategy
from qlib.contrib.strategy.signal_strategy import BaseSignalStrategy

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


def select_sells_buys(
    ranked: list[str],
    held: list[str],
    topk: int,
    buffer: int = 0,
    n_drop: int | None = None,
) -> tuple[list[str], list[str]]:
    """按排名缓冲 + 每日卖出上限决定卖什么、买什么。

    参数
    ----
    ranked : 按信号从好到差排列的标的列表
    held : 当前持仓
    topk : 目标持仓数
    buffer : 排名缓冲带 —— 持仓排名跌出 ``topk + buffer`` 才卖
    n_drop : 每日最多卖出的数量（None = 不限）。**必须有上限**：
        否则一旦触发就卖掉全部带外持仓，换手反而失控。

    返回
    ----
    (卖出列表, 买入列表)，买入数 = 卖出数 + 建仓补足到 topk 的部分，
    且不会买入仍在持仓的标的。
    """
    rank_of = {code: index + 1 for index, code in enumerate(ranked)}
    band = topk + buffer
    held_set = set(held)

    # 跌出缓冲带的持仓（按排名从差到好排序）
    out_of_band = [code for code in held if rank_of.get(code, band + 1) > band]
    out_of_band.sort(key=lambda code: rank_of.get(code, band + 1), reverse=True)
    sell = out_of_band if n_drop is None else out_of_band[: max(0, n_drop)]

    remaining = held_set - set(sell)
    candidates = [code for code in ranked if code not in remaining]
    # 买入数：替换卖出的 + 把持仓补足到 topk（空仓时就是建仓）
    buy_count = len(sell) + max(0, topk - len(held))
    buy = candidates[:buy_count]
    return sell, buy


class BufferedTopkStrategy(BaseSignalStrategy):
    """带排名缓冲的 TopK 组合策略（见模块文档）。"""

    def __init__(
        self,
        *,
        topk: int,
        buffer: int = 0,
        n_drop: int | None = None,
        hold_thresh: int = 1,
        forbid_all_trade_at_limit: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if topk < 1:
            raise ValueError(f"topk 必须 >= 1，收到 {topk}")
        if buffer < 0:
            raise ValueError(f"buffer 必须 >= 0，收到 {buffer}")
        if n_drop is not None and n_drop < 0:
            raise ValueError(f"n_drop 必须 >= 0，收到 {n_drop}")
        self.topk = int(topk)
        self.buffer = int(buffer)
        self.n_drop = None if n_drop is None else int(n_drop)
        self.hold_thresh = int(hold_thresh)
        self.forbid_all_trade_at_limit = forbid_all_trade_at_limit

    def generate_trade_decision(self, execute_result: Any = None) -> Any:
        trade_step = self.trade_calendar.get_trade_step()
        trade_start_time, trade_end_time = self.trade_calendar.get_step_time(trade_step)
        pred_start_time, pred_end_time = self.trade_calendar.get_step_time(trade_step, shift=1)

        pred_score = self.signal.get_signal(start_time=pred_start_time, end_time=pred_end_time)
        if isinstance(pred_score, pd.DataFrame):
            pred_score = pred_score.iloc[:, 0]
        if pred_score is None:
            return TradeDecisionWO([], self)

        current_temp = copy.deepcopy(self.trade_position)
        cash = current_temp.get_cash()
        current_stock_list = current_temp.get_stock_list()
        ranked = list(pred_score.sort_values(ascending=False).index)
        sell, buy = select_sells_buys(
            ranked, list(current_stock_list), self.topk, self.buffer, self.n_drop
        )

        sell_order_list = []
        buy_order_list = []

        for code in current_stock_list:
            if not self.trade_exchange.is_stock_tradable(
                stock_id=code,
                start_time=trade_start_time,
                end_time=trade_end_time,
                direction=None if self.forbid_all_trade_at_limit else OrderDir.SELL,
            ):
                continue
            if code not in sell:
                continue
            time_per_step = self.trade_calendar.get_freq()
            if current_temp.get_stock_count(code, bar=time_per_step) < self.hold_thresh:
                continue
            sell_order = Order(
                stock_id=code,
                amount=current_temp.get_stock_amount(code=code),
                start_time=trade_start_time,
                end_time=trade_end_time,
                direction=Order.SELL,
            )
            if self.trade_exchange.check_order(sell_order):
                sell_order_list.append(sell_order)
                trade_val, trade_cost, _ = self.trade_exchange.deal_order(sell_order, position=current_temp)
                cash += trade_val - trade_cost

        value = cash / len(buy) if len(buy) > 0 else 0
        for code in buy:
            if not self.trade_exchange.is_stock_tradable(
                stock_id=code,
                start_time=trade_start_time,
                end_time=trade_end_time,
                direction=None if self.forbid_all_trade_at_limit else OrderDir.BUY,
            ):
                continue
            buy_price = self.trade_exchange.get_deal_price(
                stock_id=code, start_time=trade_start_time, end_time=trade_end_time, direction=OrderDir.BUY
            )
            buy_amount = value / buy_price
            factor = self.trade_exchange.get_factor(stock_id=code, start_time=trade_start_time, end_time=trade_end_time)
            buy_amount = self.trade_exchange.round_amount_by_trade_unit(buy_amount, factor)
            buy_order_list.append(
                Order(
                    stock_id=code,
                    amount=buy_amount,
                    start_time=trade_start_time,
                    end_time=trade_end_time,
                    direction=Order.BUY,
                )
            )
        return TradeDecisionWO(sell_order_list + buy_order_list, self)


class PeriodicTopkStrategy(TopkDropoutStrategy):
    """按固定周期整体重排的 TopK 策略。

    每 ``period`` 个交易日重排一次（卖出所有持仓、买入当时信号最好的 ``topk`` 只），
    其余交易日不交易。这样持仓年龄集中在 ``period`` 天附近，与信号的有效期对齐，
    同时换手率从「每日换 n_drop/topk」变成「每 period 天换 100%」。

    建议配合 ``n_drop == topk`` 使用（整体重排）。

    实测结论：它在 valid 段优于每日部分换仓，但在 6 窗口 × 3 seed 的样本外检验中
    **全面更差** —— 每日部分换仓能持续收割排名动态，固定周期会丢掉中间机会。
    保留它作为「成本不确定时的低换手备选」。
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
