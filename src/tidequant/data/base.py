"""数据渠道抽象。

每个 provider 负责回答四件事：能不能用、交易日历、标的列表、单只标的的日线
（原始 OHLCV + 复权因子）。

设计要点：

- **不复权价 + 复权因子**分开给，由写入层换算成 qlib 口径（见 ``qlib_bin`` 与
  ``sync``）—— 这样口径转换只有一处实现，各 provider 不用各自理解 qlib 的格式；
- **默认用后复权因子**：后复权的历史价格不随新数据改变，增量追加安全；
- 抓取**串行 + 小延迟**：上游（尤其东财）对并发很敏感，容易被限流封禁。
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any

import pandas as pd

# 日线标准列
BAR_COLUMNS = ["date", "open", "high", "low", "close", "volume", "factor"]


class ProviderError(RuntimeError):
    """provider 不可用或抓取失败。"""


class Provider(ABC):
    """数据渠道基类。"""

    name: str = "base"
    description: str = ""
    requires: list[str] = []

    def __init__(self, delay: float = 0.3) -> None:
        self.delay = delay

    # -- 可用性 ---------------------------------------------------------
    def available(self) -> tuple[bool, str]:
        """返回 (是否可用, 原因)。不可用时要给出**可执行**的原因。"""
        for requirement in self.requires:
            if requirement.startswith("pip:"):
                module = requirement.split(":", 1)[1]
                try:
                    __import__(module)
                except ImportError:
                    return False, f"缺少依赖 {module}（pip install {module}）"
            elif requirement.startswith("env:"):
                import os

                name = requirement.split(":", 1)[1]
                if not os.environ.get(name):
                    return False, f"缺少环境变量 {name}（该渠道需要 token）"
        return True, "可用"

    # -- 数据 ------------------------------------------------------------
    @abstractmethod
    def trading_calendar(self, start: str, end: str) -> list[str]:
        """返回 ``YYYY-MM-DD`` 列表。"""

    @abstractmethod
    def instruments(self) -> list[str]:
        """返回标的代码列表（qlib 风格，如 ``SH600000``）。"""

    @abstractmethod
    def daily_bars(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        """返回单只标的的日线，列见 :data:`BAR_COLUMNS`。"""

    def index_constituents(self, index_code: str) -> list[str]:
        """返回指数当前成分股（qlib 风格代码）。

        index_code 用中证指数代码：``000300`` 沪深300、``000905`` 中证500、
        ``000903`` 中证100。不支持时返回空列表。
        """
        return []

    # -- 辅助 ------------------------------------------------------------
    def _sleep(self) -> None:
        if self.delay > 0:
            time.sleep(self.delay)

    @staticmethod
    def _normalize_symbol(symbol: str) -> str:
        """把各种代码写法统一成 qlib 风格 ``SH600000``。"""
        symbol = symbol.strip().upper()
        if symbol.startswith(("SH", "SZ", "BJ")):
            return symbol
        if symbol.startswith("92"):
            return "BJ" + symbol  # 北交所新代码段
        if symbol.startswith(("6", "9")):
            return "SH" + symbol
        if symbol.startswith(("0", "2", "3")):
            return "SZ" + symbol
        if symbol.startswith(("4", "8")):
            return "BJ" + symbol
        return symbol

    @staticmethod
    def _to_float(value: Any) -> float:
        try:
            text = str(value).strip()
            return float(text) if text not in ("", "nan", "None") else float("nan")
        except (TypeError, ValueError):
            return float("nan")


def get_provider(name: str, **kwargs: Any) -> Provider:
    """按名字取 provider。"""
    from tidequant.data.providers import get_provider as _get

    return _get(name, **kwargs)
