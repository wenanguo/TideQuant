"""数据集装配：Alpha158 特征处理与 train/valid/test 三段 DatasetH。"""

from __future__ import annotations

from typing import Any

from tidequant.config import ExperimentConfig


def build_handler(cfg: ExperimentConfig) -> Any:
    """构造 qlib 的 DataHandlerLP（Alpha158 特征集）。"""
    if cfg.handler.custom_features:
        raise NotImplementedError(
            "handler.custom_features 尚未实现（属于 MVP 之后的扩展项），"
            f"当前收到: {cfg.handler.custom_features}"
        )
    from qlib.contrib.data.handler import DataHandlerLP
    from qlib.contrib.data.loader import Alpha158DL

    loader = Alpha158DL(
        config={
            "label": (cfg.handler.label,),
        }
    )
    return DataHandlerLP(
        instruments=cfg.data.universe,
        start_time=cfg.segments.train[0],
        end_time=cfg.segments.test[1],
        data_loader=loader,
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


def fetch_label(handler: Any, cfg: ExperimentConfig) -> Any:
    """取回 test 段的标签（次日收益），用于计算 IC。"""
    df = handler.fetch(
        col_set=["LABEL0"],
        start_time=cfg.segments.test[0],
        end_time=cfg.segments.test[1],
    )
    return df["LABEL0"]
