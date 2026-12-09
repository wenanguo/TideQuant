"""数据集一致性审计：对比两套数据集的日收益，定位口径差异或写入错位。

用途：数据更新、换数据源、重建数据集之后，用它回答「两套数据到底差在哪」。

- **相关性普遍偏低但不为负** → 多半是复权口径不同（除权日处理方式有差异）
- **部分标的的相关性为负 / 明显错位** → 写入时没有按日历位置对齐（历史 bug）
- **相关性接近 1** → 两套数据基本一致
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from tidequant.data.qlib_bin import field_path, read_header, read_values
from tidequant.data.sync import read_calendar


@dataclass
class AuditRow:
    """单只标的的对比结果。"""

    symbol: str
    corr: float
    n_days: int


@dataclass
class AuditResult:
    """一次审计的汇总。"""

    baseline: Path
    other: Path
    rows: list[AuditRow] = field(default_factory=list)
    note: str = ""

    @property
    def n(self) -> int:
        return len(self.rows)

    def summary(self) -> dict:
        if not self.rows:
            return {}
        corr = pd.Series([r.corr for r in self.rows], dtype=float)
        return {
            "n_symbols": self.n,
            "corr_median": float(corr.median()),
            "corr_p05": float(corr.quantile(0.05)),
            "corr_p95": float(corr.quantile(0.95)),
            "below_0_9": int((corr < 0.9).sum()),
            "below_0_7": int((corr < 0.7).sum()),
            "below_0_5": int((corr < 0.5).sum()),
            "negative": int((corr < 0).sum()),
        }


def daily_returns(provider_dir: Path, symbol: str) -> pd.Series:
    """读出某只标的的日收益序列（datetime 索引）。"""
    provider_dir = Path(provider_dir)
    calendar = read_calendar(provider_dir)
    head = read_header(field_path(provider_dir, symbol, "close"))
    close = read_values(field_path(provider_dir, symbol, "close"))
    if len(close) == 0:
        return pd.Series(dtype=float)
    index = pd.to_datetime([calendar[head + i] for i in range(len(close))])
    return pd.Series(close, index=index).pct_change().dropna()


def audit_datasets(baseline: Path, other: Path, symbols: list[str] | None = None) -> AuditResult:
    """对比两个数据集在给定标的上的日收益一致性。"""
    baseline, other = Path(baseline), Path(other)
    result = AuditResult(baseline=baseline, other=other)

    if symbols is None:
        instrument_file = baseline / "instruments" / "csi300.txt"
        if instrument_file.is_file():
            symbols = [
                line.split("\t")[0] for line in instrument_file.read_text(encoding="utf-8").splitlines() if line.strip()
            ]
        else:
            symbols = []

    for symbol in symbols:
        old = daily_returns(baseline, symbol)
        new = daily_returns(other, symbol)
        if len(old) < 200 or len(new) < 200:
            continue
        common = old.index.intersection(new.index)
        if len(common) < 200:
            continue
        a = old.reindex(common)
        b = new.reindex(common)
        corr = float(a.corr(b))
        if corr != corr:  # NaN
            continue
        result.rows.append(AuditRow(symbol=symbol, corr=corr, n_days=len(common)))
    return result


def format_audit(result: AuditResult) -> str:
    """把审计结果整理成可读文本。"""
    stats = result.summary()
    if not stats:
        return f"没有可比较的标的（{result.baseline} vs {result.other}）"
    lines = [
        f"基准: {result.baseline}",
        f"对比: {result.other}",
        f"可比较标的: {stats['n_symbols']}",
        "日收益相关性: "
        f"中位数 {stats['corr_median']:.4f} · 5% 分位 {stats['corr_p05']:.4f} "
        f"· 95% 分位 {stats['corr_p95']:.4f}",
        f"相关性 < 0.9: {stats['below_0_9']} · < 0.7: {stats['below_0_7']} "
        f"· < 0.5: {stats['below_0_5']} · 为负: {stats['negative']}",
    ]
    worst = sorted(result.rows, key=lambda r: r.corr)[:5]
    if worst:
        lines.append("差异最大的标的: " + ", ".join(f"{r.symbol}({r.corr:.3f})" for r in worst))
    if stats["negative"] > 0:
        lines.append("⚠ 存在相关性为负的标的 —— 通常意味着写入时未按日历位置对齐（数据错位）")
    elif stats["corr_median"] < 0.3:
        lines.append("⚠ 相关性普遍接近 0 —— 典型的整体错位（写入未按日历位置对齐），或两套数据的日期序列完全对不上")
    elif stats["corr_median"] < 0.9:
        lines.append("ℹ 相关性整体偏低但为正 —— 多半是复权口径不同（除权日处理有差异）")
    return "\n".join(lines)
