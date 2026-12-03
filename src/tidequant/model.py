"""模型装配：按配置实例化 qlib 模型。"""

from __future__ import annotations

from typing import Any

from tidequant.config import ExperimentConfig


def build_model(cfg: ExperimentConfig) -> Any:
    """用 qlib 的 init_instance_by_config 实例化模型。"""
    from qlib.utils import init_instance_by_config

    return init_instance_by_config(
        {
            "class": cfg.model.class_,
            "module_path": cfg.model.module_path,
            "kwargs": dict(cfg.model.kwargs),
        }
    )
