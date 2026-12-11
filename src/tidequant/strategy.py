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

import numpy as np
import pandas as pd
from qlib.backtest.decision import Order, OrderDir, TradeDecisionWO
from qlib.contrib.strategy import TopkDropoutStrategy
from qlib.contrib.strategy.signal_strategy import BaseSignalStrategy

from tidequant.beta import solve_target_weights
from tidequant.config import ExperimentConfig


def build_strategy_config(cfg: ExperimentConfig, pred: pd.Series, **extra: Any) -> dict[str, Any]:
    """构造 qlib 策略配置，把预测信号注入策略 kwargs。"""
    return {
        "class": cfg.strategy.class_,
        "module_path": cfg.strategy.module_path,
        "kwargs": {**cfg.strategy.kwargs, "signal": pred, **extra},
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

    def target_weights(self, buy: list[str]) -> dict[str, float]:
        """买入标的的目标权重（等权）。

        子类可以改写这个钩子来改变权重分配方式（例如按 beta 调整）。
        """
        if not buy:
            return {}
        weight = 1.0 / len(buy)
        return {code: weight for code in buy}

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
        sell, buy = select_sells_buys(ranked, list(current_stock_list), self.topk, self.buffer, self.n_drop)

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

        weights = self.target_weights(buy)
        value = cash if len(buy) > 0 else 0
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
            buy_amount = value * weights.get(code, 0.0) / buy_price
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


class BetaTargetStrategy(BufferedTopkStrategy):
    """按 **目标组合 beta** 分配权重的 TopK 策略。

    动机：§15 的归因显示，组合的亏损很大一部分来自 **beta 拖累**（2022 年 beta 1.20
    贡献了 -26%），而 alpha 是正的。于是「降低组合 beta」是一个直接的改进方向。

    与等权 TopK 的差别：**买入金额按目标权重分配**，权重由 beta 约束解出 ——
    低 beta 的标的权重更高，高 beta 的更低，使组合 beta 逼近 ``target_beta``。

    ⚠ **纯多头做不到 beta = 0**：A 股几乎全是正 beta，组合 beta 的可行区间是
    ``[min(beta_i), max(beta_i)]``。目标不可达时求解器返回**最接近的可行解**
    （而不是报错），并在权重里体现为「尽量集中到低 beta 标的」。

    ⚠ beta 必须是 **point-in-time** 的：``betas`` 是「日期 × 标的」的滚动 beta 矩阵，
    第 T 行只用到 T-1 及之前的收益（``tidequant.beta.rolling_betas`` 已做 shift(1)）。

    权重跟踪：每天把组合拉回目标权重（只交易偏离的部分），
    卖出受 ``hold_thresh``（最短持有天数）约束。
    """

    def __init__(
        self,
        *,
        betas: pd.DataFrame,
        target_beta: float = 0.8,
        risk_degree: float = 1.0,
        beta_tolerance: float = 1e-4,
        beta_window: int = 120,
        max_weight: float = 0.10,
        cash_buffer: float = 0.95,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.betas = betas
        self.target_beta = float(target_beta)
        self.risk_degree = float(risk_degree)
        self.beta_tolerance = float(beta_tolerance)
        # beta_window 只用于**预计算** beta（回测前一步完成），策略本身不再需要
        self.beta_window = int(beta_window)
        # 单票权重上限 —— 目标 beta 不可达时，防止权重全压到最低 beta 的几只票上
        self.max_weight = float(max_weight)
        # 买入预算相对账面现金的比例（留出费用与成交失败的余量）
        self.cash_buffer = float(cash_buffer)
        if not 0 < self.risk_degree <= 1:
            raise ValueError(f"risk_degree 必须落在 (0, 1]，收到 {risk_degree}")

    def _beta_row(self, when: pd.Timestamp) -> pd.Series:
        """取截至 ``when``（含）最新的一行 beta。"""
        index = self.betas.index
        if len(index) == 0:
            return pd.Series(dtype=float)
        pos = index.searchsorted(when, side="right") - 1
        if pos < 0:
            return pd.Series(dtype=float)
        return self.betas.iloc[pos]

    def target_weights(self, buy: list[str]) -> dict[str, float]:
        """按目标 beta 解出买入标的的权重。"""
        if not buy:
            return {}
        betas_row = self._beta_row(
            pd.Timestamp(self.trade_calendar.get_step_time(self.trade_calendar.get_trade_step())[0])
        )
        values = np.array([float(betas_row.get(code, np.nan)) for code in buy], dtype=float)
        solution = solve_target_weights(values, self.target_beta, max_weight=self.max_weight)
        weights = solution.weights
        total = weights.sum()
        if total <= 0:
            return {code: 1.0 / len(buy) for code in buy}
        return {code: float(weights[i]) for i, code in enumerate(buy)}

    def generate_trade_decision(self, execute_result: Any = None) -> Any:
        """按目标权重交易（而非等权买入）。"""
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
        held = list(current_temp.get_stock_list())
        ranked = list(pred_score.sort_values(ascending=False).index)
        desired = [code for code in ranked if code in set(ranked)][: self.topk]

        # 当前持仓市值与总资产
        prices: dict[str, float] = {}
        for code in held:
            price = self.trade_exchange.get_deal_price(
                stock_id=code, start_time=trade_start_time, end_time=trade_end_time, direction=OrderDir.SELL
            )
            prices[code] = float(price) if price else 0.0
        stock_value = sum(current_temp.get_stock_amount(code) * prices.get(code, 0.0) for code in held)
        total_value = cash + stock_value
        if total_value <= 0:
            return TradeDecisionWO([], self)

        betas_row = self._beta_row(pd.Timestamp(trade_start_time))
        beta_values = np.array([float(betas_row.get(code, np.nan)) for code in desired], dtype=float)
        solution = solve_target_weights(beta_values, self.target_beta, max_weight=self.max_weight)
        weights = solution.weights / solution.weights.sum() if solution.weights.sum() > 0 else None
        if weights is None:
            return TradeDecisionWO([], self)

        target_value = {code: total_value * self.risk_degree * float(weights[i]) for i, code in enumerate(desired)}
        current_value = {code: current_temp.get_stock_amount(code) * prices.get(code, 0.0) for code in held}

        sell_order_list: list[Order] = []
        buy_order_list: list[Order] = []

        # 卖出：不在目标组合里的全卖；超配的部分卖
        for code in held:
            if not self.trade_exchange.is_stock_tradable(
                stock_id=code,
                start_time=trade_start_time,
                end_time=trade_end_time,
                direction=None if self.forbid_all_trade_at_limit else OrderDir.SELL,
            ):
                continue
            if current_temp.get_stock_count(code, bar=self.trade_calendar.get_freq()) < self.hold_thresh:
                continue
            keep = target_value.get(code, 0.0)
            excess = current_value.get(code, 0.0) - keep
            if excess <= 1e-6:
                continue
            price = prices.get(code, 0.0)
            if price <= 0:
                continue
            sell_amount = min(excess / price, current_temp.get_stock_amount(code))
            sell_order = Order(
                stock_id=code,
                amount=sell_amount,
                start_time=trade_start_time,
                end_time=trade_end_time,
                direction=Order.SELL,
            )
            if self.trade_exchange.check_order(sell_order):
                sell_order_list.append(sell_order)
                trade_val, trade_cost, _ = self.trade_exchange.deal_order(sell_order, position=current_temp)
                cash += trade_val - trade_cost

        # 买入：不足目标权重的补足
        # ⚠ 现金必须**逐笔递减** —— 用同一份现金快照会让每笔买入都能用满现金，
        #   现金变负 ⇒ 隐性杠杆 ⇒ 毛收益出现 -278% 这种荒谬数字。
        # ⚠ 还要留出**费用与成交失败的余量**：卖出可能因涨跌停/停牌失败，
        #   qlib 执行器并不会阻止透支，于是买入金额必须比账面现金更保守。
        remaining_cash = cash * self.cash_buffer
        for code in desired:
            if not self.trade_exchange.is_stock_tradable(
                stock_id=code,
                start_time=trade_start_time,
                end_time=trade_end_time,
                direction=None if self.forbid_all_trade_at_limit else OrderDir.BUY,
            ):
                continue
            need = target_value.get(code, 0.0) - current_value.get(code, 0.0)
            if need <= 1e-6:
                continue
            buy_price = self.trade_exchange.get_deal_price(
                stock_id=code, start_time=trade_start_time, end_time=trade_end_time, direction=OrderDir.BUY
            )
            if not buy_price:
                continue
            buy_amount = min(need / buy_price, remaining_cash / buy_price)
            if buy_amount <= 0:
                continue
            factor = self.trade_exchange.get_factor(stock_id=code, start_time=trade_start_time, end_time=trade_end_time)
            buy_amount = self.trade_exchange.round_amount_by_trade_unit(buy_amount, factor)
            if buy_amount <= 0:
                continue
            remaining_cash -= buy_amount * buy_price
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
