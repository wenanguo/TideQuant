"""组合策略构造。"""

from __future__ import annotations

from typing import Any

import pandas as pd

from tidequant.config import ExperimentConfig


def build_strategy_config(cfg: ExperimentConfig, pred: pd.Series) -> dict[str, Any]:
    """构造 qlib 策略配置，把预测信号注入策略 kwargs。"""
    return {
        "class": cfg.strategy.class_,
        "module_path": cfg.strategy.module_path,
        "kwargs": {**cfg.strategy.kwargs, "signal": pred},
    }
