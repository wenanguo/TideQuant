"""数据集装配：Alpha158 特征处理与 train/valid/test 三段 DatasetH。"""

from __future__ import annotations

import re
from typing import Any

from tidequant.config import ExperimentConfig


def build_handler(cfg: ExperimentConfig) -> Any:
    """构造 qlib 的 DataHandlerLP（Alpha158 特征集）。"""
    if cfg.handler.custom_features:
        raise NotImplementedError(
            f"handler.custom_features 尚未实现（属于 MVP 之后的扩展项），当前收到: {cfg.handler.custom_features}"
        )
    from qlib.contrib.data.handler import Alpha158

    handler = Alpha158(
        instruments=cfg.data.universe,
        start_time=cfg.segments.train[0],
        end_time=cfg.segments.test[1],
        label=([cfg.handler.label], ["LABEL0"]),
    )

    # 复权口径：raw = 用原始交易价（$close/$factor），消除复权价带来的前视偏差。
    # qlib 的 Alpha158 内部先构造好 loader 再取数（取数是惰性的），所以在这里
    # 改写表达式配置即可生效。
    if getattr(cfg.handler, "adjust", "adjusted") == "raw":
        loader = getattr(handler, "data_loader", None)
        if loader is not None and hasattr(loader, "fields"):
            loader.fields = rewrite_fields_to_raw_price(loader.fields)
    return handler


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


STYLE_EXPRESSIONS = {
    # 本地数据没有市值/行业，只能用价量构造风格代理（只能近似，不能当作真实风格因子）
    "size": "Mean($close*$volume, 20)",  # 规模代理：20 日均额
    "volatility": "Std(Ref($close/Ref($close, 1)-1, 1), 20)",  # 波动率
    "reversal": "Ref($close, 1)/Ref($close, 21) - 1",  # 反转：过去 20 日收益
    "momentum": "Ref($close, 1)/Ref($close, 61) - 1",  # 动量：过去 60 日收益
}


def fetch_style_factors(
    cfg: ExperimentConfig,
    styles: dict[str, str] | None = None,
    segment: str = "test",
) -> dict[str, Any]:
    """取各风格代理的截面值（默认用价量代理，见 ``STYLE_EXPRESSIONS``）。"""
    from qlib.data import D

    start, end = _segment_range(cfg, segment)
    expressions = styles or STYLE_EXPRESSIONS
    out: dict[str, Any] = {}
    for name, expression in expressions.items():
        df = D.features(
            D.instruments(cfg.data.universe),
            [expression],
            start_time=start,
            end_time=end,
            freq="day",
        )
        out[name] = df[df.columns[0]]
    return out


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


_PRICE_FIELD_RE = re.compile(r"\$(open|high|low|close|vwap)\b")


def rewrite_to_raw_price(node: Any) -> Any:
    """把表达式里的价格字段换成**原始交易价**（$close/$factor 等）。

    qlib 的 $close 是复权价：它的水平里包含**未来**的分红/送转信息
    （复权/原始 的比值会随时间变化）。用复权价的**水平**类特征训练，
    模型会学到「复权价高 → 未来分红多」这类伪信号 —— 回测业绩被系统性高估。

    收益率类特征（比值）不受影响（复权因子在分子分母上约掉），但价格水平类
    （$close、Mean($close,20)、$high/$low…）必须换成原始价才没有前视偏差。
    """
    if isinstance(node, str):
        return _PRICE_FIELD_RE.sub(lambda m: f"{m.group(0)}/$factor", node)
    if isinstance(node, list):
        return [rewrite_to_raw_price(item) for item in node]
    if isinstance(node, tuple):
        return tuple(rewrite_to_raw_price(item) for item in node)
    if isinstance(node, dict):
        return {key: rewrite_to_raw_price(value) for key, value in node.items()}
    return node


def rewrite_fields_to_raw_price(fields: dict) -> dict:
    """把 loader 已解析的 ``fields`` 里的**表达式**换成原始价（列名不动）。

    qlib 的 ``DLWParser`` 会把 config 解析成 ``self.fields = {组: (表达式列表, 列名列表)}``，
    并**不保留原 config** —— 所以要改写 fields，且只能改表达式、不能改列名。
    """
    out: dict = {}
    for group, spec in fields.items():
        if isinstance(spec, tuple) and len(spec) == 2:
            exprs, names = spec
            out[group] = (rewrite_to_raw_price(exprs), names)
        else:
            out[group] = spec
    return out
