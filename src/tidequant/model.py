"""模型装配：按配置实例化 qlib 模型。"""

from __future__ import annotations

from typing import Any

from tidequant.config import ExperimentConfig


def build_model(cfg: ExperimentConfig) -> Any:
    """用 qlib 的 init_instance_by_config 实例化模型。

    配置里的 ``experiment.seed`` 会作为 LightGBM 的 ``seed`` 参数传入，
    保证同一份配置能复现出同一次训练。
    """
    from qlib.utils import init_instance_by_config

    kwargs = dict(cfg.model.kwargs)
    kwargs.setdefault("seed", cfg.experiment.seed)
    return init_instance_by_config(
        {
            "class": cfg.model.class_,
            "module_path": cfg.model.module_path,
            "kwargs": kwargs,
        }
    )
