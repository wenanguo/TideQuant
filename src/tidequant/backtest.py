"""回测执行：调用 qlib.backtest 并取回组合日报与持仓。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from tidequant.config import ExperimentConfig
from tidequant.strategy import build_strategy_config

# qlib 的 Position 里除了标的，还有这些非标的字段
_NON_INSTRUMENT_KEYS = {"cash", "now_account_value"}


@dataclass
class BacktestResult:
    """回测产物。"""

    report_normal: pd.DataFrame
    positions: pd.DataFrame


def _qlib_backtest(**kwargs: Any) -> Any:
    """对 qlib.backtest.backtest 的薄封装，便于测试时替换。"""
    from qlib.backtest import backtest

    return backtest(**kwargs)


def backtest_time_range(cfg: ExperimentConfig, segment: str = "test") -> tuple[str, str]:
    """回测的时间区间。

    两个 qlib 约束决定了这里的取值：

    1. 回测上界是**开区间**语义（qlib 用 ``locate_index`` 定位步数）；
    2. 生成最后一个交易步时需要「下一个交易日」的价格（``get_step_time`` 会读
       日历的下一项）。因此当 test 段的最后一天就是数据的最后一个交易日时，
       这一天无法成交（没有次日价格），必须回退到倒数第二个交易日。

    实际成交的交易日因此严格落在 test 段内，只是不含数据末尾那一天。
    """
    import bisect

    import pandas as pd
    from qlib.data import D

    if not hasattr(cfg.segments, segment):
        raise ValueError(f"未知区间: {segment}（可选: train/valid/test）")
    calendar = list(D.calendar(freq="day"))
    stamps = [pd.Timestamp(day) for day in calendar]
    start = pd.Timestamp(getattr(cfg.segments, segment)[0])
    end = pd.Timestamp(getattr(cfg.segments, segment)[1])

    start_index = bisect.bisect_left(stamps, start)
    end_index = bisect.bisect_right(stamps, end) - 1
    if end_index >= len(stamps) - 1:
        # 最后一天没有次日价格，向前退一个交易日
        end_index = len(stamps) - 2
    if end_index < start_index:
        raise RuntimeError(f"回测区间无效：{segment} 段在数据末尾之前没有任何可交易日")
    return str(getattr(cfg.segments, segment)[0]), str(stamps[end_index].date())


def run_backtest(cfg: ExperimentConfig, pred: pd.Series, segment: str = "test") -> BacktestResult:
    """在 test 区间上跑组合回测。

    回测区间严格等于 ``segments.test``（上界按 qlib 的开区间约定平移一天）；
    任何空结果都直接报错，不产出空报告冒充成功。
    """
    start_time, end_time = backtest_time_range(cfg, segment)
    strategy = build_strategy_config(cfg, pred, **_strategy_extras(cfg, pred, start_time, end_time))
    portfolio_dict, _indicator_dict = _qlib_backtest(
        start_time=start_time,
        end_time=end_time,
        strategy=strategy,
        executor={
            "class": "SimulatorExecutor",
            "module_path": "qlib.backtest.executor",
            "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True},
        },
        benchmark=cfg.backtest.benchmark,
        account=cfg.backtest.account,
        exchange_kwargs=dict(cfg.backtest.exchange_kwargs),
    )

    if not portfolio_dict:
        raise RuntimeError("回测未产生任何结果（portfolio_dict 为空）")
    report_normal, raw_positions = _pick_day(portfolio_dict)
    if report_normal is None or report_normal.empty:
        raise RuntimeError("回测产生的组合日报为空，拒绝输出空报告")
    positions = positions_to_frame(raw_positions)
    return BacktestResult(report_normal=report_normal, positions=positions)


def _strategy_extras(
    cfg: ExperimentConfig,
    pred: pd.Series,
    start_time: str,
    end_time: str,
) -> dict[str, Any]:
    """按需给策略注入额外参数（目前只有 beta 目标权重策略需要）。"""
    if cfg.strategy.class_ not in {"BetaTargetStrategy", "tidequant.strategy.BetaTargetStrategy"}:
        return {}
    from tidequant.beta import rolling_betas

    symbols = _prediction_symbols(pred)
    if not symbols:
        raise RuntimeError("beta 目标权重策略需要预测信号里有标的")
    warmup = int(cfg.strategy.kwargs.get("beta_window", 120))
    fetch_start = (pd.Timestamp(start_time) - pd.Timedelta(days=int(warmup * 1.8))).strftime("%Y-%m-%d")
    prices = _fetch_close_matrix(symbols, fetch_start, end_time)
    bench = _fetch_close_series(cfg.backtest.benchmark, fetch_start, end_time)
    betas = rolling_betas(prices, bench, window=warmup)
    return {"betas": betas}


def _prediction_symbols(pred: pd.Series) -> list[str]:
    """从预测序列里取出标的代码。

    index 可能是 ``(instrument, datetime)``，也可能是 ``(datetime, instrument)``
    （项目里两种顺序都出现过）—— 优先按 level 的名字取，取不到再退回第一层。
    """
    index = pred.index
    if isinstance(index, pd.MultiIndex):
        names = list(index.names)
        if "instrument" in names:
            level = index.get_level_values(names.index("instrument"))
        else:
            level = index.get_level_values(0)
    else:
        level = index
    return sorted({str(code) for code in level})


def _fetch_close_matrix(symbols: list[str], start_time: str, end_time: str) -> pd.DataFrame:
    """取一批标的的收盘价矩阵（复权价）。"""
    from qlib.data import D

    frame = D.features(symbols, ["$close"], start_time=start_time, end_time=end_time)
    if frame.empty:
        raise RuntimeError(f"beta 计算取不到价格数据（{start_time}~{end_time}）")
    return frame["$close"].unstack(level=0).sort_index()


def _fetch_close_series(symbol: str, start_time: str, end_time: str) -> pd.Series:
    """取单个标的（通常是基准指数）的收盘价序列。"""
    from qlib.data import D

    frame = D.features([symbol], ["$close"], start_time=start_time, end_time=end_time)
    if frame.empty:
        raise RuntimeError(f"beta 计算取不到基准 {symbol} 的价格数据")
    return frame["$close"].unstack(level=0).iloc[:, 0].sort_index()


def positions_to_frame(raw_positions: Any) -> pd.DataFrame:
    """把 qlib 的 ``dict[datetime, Position]`` 转成 tidy 的持仓明细表。

    输出列：``datetime``、``instrument``、``amount``。
    """
    rows = []
    items = raw_positions.items() if hasattr(raw_positions, "items") else []
    for date, position in items:
        holdings = getattr(position, "position", {}) or {}
        for instrument, value in holdings.items():
            if instrument in _NON_INSTRUMENT_KEYS:
                continue
            amount = value.get("amount") if isinstance(value, dict) else value
            rows.append({"datetime": date, "instrument": instrument, "amount": amount})
    frame = pd.DataFrame(rows, columns=["datetime", "instrument", "amount"])
    if not frame.empty:
        frame = frame.sort_values(["datetime", "instrument"]).reset_index(drop=True)
    return frame


def _pick_day(portfolio_dict: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """从回测产物里取出日频的 (report_normal, positions)。

    qlib 的频率键可能是 ``day`` 也可能是 ``1day``（Freq.parse 的表示）。
    """
    for key in ("day", "1day"):
        if key in portfolio_dict:
            return portfolio_dict[key]
    for key, value in portfolio_dict.items():
        if str(key).endswith("day"):
            return value
    raise RuntimeError(f"回测结果中没有日频数据（可用键: {list(portfolio_dict)}）")
