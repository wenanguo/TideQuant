"""实验配置模型：YAML 加载、校验与点分路径覆盖。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

DEFAULT_LABEL = "Ref($close, -2)/Ref($close, -1) - 1"


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class ExperimentMeta(_Base):
    name: str
    tag: str | None = None
    seed: int = 42


class DataConfig(_Base):
    provider_uri: str | None = None
    region: str = "cn"
    universe: str = "csi300"
    cache_dir: str = ".tidequant/cache"
    # qlib 计算特征时的并行进程数；None = 用 qlib 默认（CPU 核数）。
    # 内存紧张时调小（例如 4）可显著降低峰值内存。
    kernels: int | None = None


class HandlerConfig(_Base):
    name: str = "alpha158"
    custom_features: list[str] = Field(default_factory=list)
    label: str = DEFAULT_LABEL
    # 复权口径：
    #   "adjusted"（默认）= 用 qlib 的复权价 $close —— **含未来分红信息（前视偏差）**
    #   "raw"              = 用原始交易价 $close/$factor —— 无前视偏差
    adjust: str = "adjusted"


class ModelConfig(_Base):
    class_: str = Field(default="LGBModel", alias="class")
    module_path: str = "qlib.contrib.model.gbdt"
    kwargs: dict[str, Any] = Field(default_factory=dict)


class StrategyConfig(_Base):
    class_: str = Field(default="TopkDropoutStrategy", alias="class")
    module_path: str = "qlib.contrib.strategy"
    kwargs: dict[str, Any] = Field(default_factory=dict)


class BacktestConfig(_Base):
    benchmark: str = "SH000300"
    account: float = 1e9
    exchange_kwargs: dict[str, Any] = Field(default_factory=dict)


class SegmentConfig(_Base):
    train: list[str] = Field(default_factory=lambda: ["2008-01-01", "2014-12-31"])
    valid: list[str] = Field(default_factory=lambda: ["2015-01-01", "2016-12-31"])
    test: list[str] = Field(default_factory=lambda: ["2017-01-01", "2020-09-25"])

    @field_validator("train", "valid", "test")
    @classmethod
    def _check_segment(cls, value: list[str]) -> list[str]:
        if len(value) != 2:
            raise ValueError("每个区间必须恰好包含 [开始日期, 结束日期] 两个日期")
        for item in value:
            datetime.strptime(item, "%Y-%m-%d")
        if value[0] > value[1]:
            raise ValueError(f"区间开始日期不能晚于结束日期: {value}")
        return value


class SweepConfig(_Base):
    """参数扫描配置。"""

    params: dict[str, list[Any]] = Field(default_factory=dict)
    select_by: str = "information_ratio"
    segment: str = "valid"


class WalkForwardConfig(_Base):
    """walk-forward 窗口生成规则。"""

    start: str
    train_years: int = 5
    valid_years: int = 1
    test_years: int = 1
    step_years: int = 1
    end: str | None = None


class RobustConfig(_Base):
    """稳健性检验配置。"""

    seeds: list[int] = Field(default_factory=list)
    windows: list[dict[str, list[str]]] = Field(default_factory=list)
    walk_forward: WalkForwardConfig | None = None


class ExperimentConfig(_Base):
    experiment: ExperimentMeta
    data: DataConfig = Field(default_factory=DataConfig)
    handler: HandlerConfig = Field(default_factory=HandlerConfig)
    segments: SegmentConfig = Field(default_factory=SegmentConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    strategy: StrategyConfig = Field(default_factory=StrategyConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    sweep: SweepConfig = Field(default_factory=SweepConfig)
    robust: RobustConfig = Field(default_factory=RobustConfig)


def _parse_value(raw: str) -> Any:
    lowered = raw.strip().lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        pass
    return raw


def apply_overrides(cfg: ExperimentConfig, overrides: list[str] | None = None) -> ExperimentConfig:
    """按 ``a.b.c=value`` 形式覆盖配置；未知路径直接报错，不静默忽略。"""
    new = cfg.model_copy(deep=True)
    for override in overrides or []:
        if "=" not in override:
            raise ValueError(f"覆盖项格式应为 path=value，收到: {override!r}")
        path, _, raw_value = override.partition("=")
        parts = [p for p in path.strip().split(".") if p]
        if not parts:
            raise ValueError(f"覆盖项缺少路径: {override!r}")
        target: Any = new
        for part in parts[:-1]:
            target = _descend(target, part, override)
        leaf = parts[-1]
        if isinstance(target, dict):
            if leaf not in target:
                raise ValueError(f"未知配置路径: {path!r}（来自 {override!r}）")
            target[leaf] = _parse_value(raw_value)
        elif isinstance(target, BaseModel):
            name = _resolve_field(target, leaf)
            if name is None:
                raise ValueError(f"未知配置路径: {path!r}（来自 {override!r}）")
            setattr(target, name, _parse_value(raw_value))
        else:
            raise ValueError(f"未知配置路径: {path!r}（来自 {override!r}）")
    return new


def _resolve_field(model: BaseModel, part: str) -> str | None:
    """在模型里找字段：先按属性名，再按别名（如 ``class`` / ``class_``）。"""
    if hasattr(model, part):
        return part
    for name, field in type(model).model_fields.items():
        if field.alias == part:
            return name
    return None


def _descend(target: Any, part: str, override: str) -> Any:
    if isinstance(target, dict):
        if part not in target:
            raise ValueError(f"未知配置路径: {part!r}（来自 {override!r}）")
        return target[part]
    if isinstance(target, BaseModel):
        name = _resolve_field(target, part)
        if name is None:
            raise ValueError(f"未知配置路径: {part!r}（来自 {override!r}）")
        return getattr(target, name)
    raise ValueError(f"未知配置路径: {part!r}（来自 {override!r}）")


def config_to_dict(cfg: ExperimentConfig) -> dict[str, Any]:
    """导出为普通 dict，``class_`` 以 YAML 中的键名 ``class`` 呈现。"""
    return cfg.model_dump(by_alias=True)


def load_config(path: str | Path, overrides: list[str] | None = None) -> ExperimentConfig:
    """读取 YAML 配置并校验；可选地应用点分路径覆盖。"""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"配置文件格式必须是映射: {path}")
    cfg = ExperimentConfig.model_validate(raw)
    return apply_overrides(cfg, overrides)
