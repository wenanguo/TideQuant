"""数据集装配：Alpha158 特征处理与 train/valid/test 三段 DatasetH。"""

from __future__ import annotations

from typing import Any

from tidequant.config import ExperimentConfig


def build_handler(cfg: ExperimentConfig) -> Any:
    """构造 qlib 的 DataHandlerLP（Alpha158 特征集）。"""
    if cfg.handler.custom_features:
        raise NotImplementedError(
            f"handler.custom_features 尚未实现（属于 MVP 之后的扩展项），当前收到: {cfg.handler.custom_features}"
        )
    from qlib.contrib.data.handler import Alpha158

    return Alpha158(
        instruments=cfg.data.universe,
        start_time=cfg.segments.train[0],
        end_time=cfg.segments.test[1],
        label=([cfg.handler.label], ["LABEL0"]),
    )


def build_dataset(cfg: ExperimentConfig, handler: Any) -> Any:
    """按配置的三段区间构造 DatasetH。"""
    from qlib.data.dataset import DatasetH

    return DatasetH(
        handler,
        segments={
            "train": (cfg.segments.train[0], cfg.segments.train[1]),
            "valid": (cfg.segments.valid[0], cfg.segments.valid[1]),
            "test": (cfg.segments.test[0], cfg.segments.test[1]),
        },
    )


def fetch_label(cfg: ExperimentConfig, segment: str = "test") -> Any:
    """取回 test 段的标签（次日收益），用于计算 IC。

    qlib 的 ``handler.fetch(col_set=["LABEL0"])`` 不可用 —— ``col_set`` 接受的是
    表达式而非处理后的列名。这里直接用 ``D.features`` 取原始标签表达式，
    索引天然是 (instrument, datetime)，与预测值对齐。
    """
    from qlib.data import D

    start, end = _segment_range(cfg, segment)
    df = D.features(
        D.instruments(cfg.data.universe),
        [cfg.handler.label],
        start_time=start,
        end_time=end,
        freq="day",
    )
    return df[df.columns[0]]


def forward_return_expression(horizon: int) -> str:
    """持有 h 天的前视收益表达式（信号在 t 日收盘后，t+1 日收盘建仓）。

    h=1 → Ref($close,-2)/Ref($close,-1)-1，与日常的“次日收益”一致。
    """
    if horizon < 1:
        raise ValueError(f"持有期必须 >= 1，收到 {horizon}")
    return f"Ref($close, -{1 + horizon})/Ref($close, -1) - 1"


def fetch_forward_returns(
    cfg: ExperimentConfig,
    horizons: list[int],
    segment: str = "test",
) -> dict[int, Any]:
    """取各持有期的前视收益序列。"""
    from qlib.data import D

    start, end = _segment_range(cfg, segment)
    out: dict[int, Any] = {}
    for horizon in horizons:
        df = D.features(
            D.instruments(cfg.data.universe),
            [forward_return_expression(horizon)],
            start_time=start,
            end_time=end,
            freq="day",
        )
        out[int(horizon)] = df[df.columns[0]]
    return out


def _segment_range(cfg: ExperimentConfig, segment: str) -> tuple[str, str]:
    """取某个区间（train/valid/test）的起止日期。"""
    if not hasattr(cfg.segments, segment):
        raise ValueError(f"未知区间: {segment}（可选: train/valid/test）")
    return tuple(getattr(cfg.segments, segment))
