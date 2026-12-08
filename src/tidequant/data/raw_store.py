"""原始层存储：抓到的数据先落这里，与 qlib 目录完全隔离。

布局::

    ~/.qlib/tidequant_raw/<provider>/bars/<symbol>.csv

每行一个交易日，列见 :data:`tidequant.data.base.BAR_COLUMNS`。
增量抓取时按标的合并去重（同一日期只保留最后一次抓到的）。
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from tidequant.data.base import BAR_COLUMNS


def raw_root(provider: str, base: Path | None = None) -> Path:
    """原始层根目录。"""
    root = Path(base) if base is not None else Path.home() / ".qlib" / "tidequant_raw"
    return root / provider


def bars_path(provider: str, symbol: str, base: Path | None = None) -> Path:
    """某只标的的原始数据文件。"""
    return raw_root(provider, base) / "bars" / f"{symbol.upper()}.csv"


def read_bars(provider: str, symbol: str, base: Path | None = None) -> pd.DataFrame:
    """读取某只标的已抓取的原始数据（没有则返回空表）。"""
    path = bars_path(provider, symbol, base)
    if not path.is_file():
        return pd.DataFrame(columns=BAR_COLUMNS)
    frame = pd.read_csv(path, dtype={"date": str})
    return frame.reindex(columns=BAR_COLUMNS)


def write_bars(provider: str, symbol: str, frame: pd.DataFrame, base: Path | None = None) -> Path:
    """合并写入某只标的的原始数据（按日期去重，新数据优先）。"""
    path = bars_path(provider, symbol, base)
    path.parent.mkdir(parents=True, exist_ok=True)
    old = read_bars(provider, symbol, base)
    if not old.empty and not frame.empty:
        merged = pd.concat([old, frame], ignore_index=True)
        merged["date"] = merged["date"].astype(str)
        merged = merged.drop_duplicates(subset=["date"], keep="last").sort_values("date")
    else:
        merged = frame.copy()
    if not merged.empty:
        merged = merged.reindex(columns=BAR_COLUMNS)
    merged.to_csv(path, index=False, encoding="utf-8")
    return path


def append_market_slice(
    provider: str,
    slice_frame: pd.DataFrame,
    base: Path | None = None,
) -> int:
    """把「某一天全市场」的数据分片写进原始层，返回写入的标的数。"""
    if slice_frame.empty:
        return 0
    count = 0
    for symbol, group in slice_frame.groupby("symbol"):
        write_bars(provider, str(symbol), group.drop(columns=["symbol"]), base)
        count += 1
    return count


def list_symbols(provider: str, base: Path | None = None) -> list[str]:
    """原始层已有的标的。"""
    directory = raw_root(provider, base) / "bars"
    if not directory.is_dir():
        return []
    return sorted(path.stem.upper() for path in directory.glob("*.csv"))


def coverage(provider: str, base: Path | None = None) -> pd.DataFrame:
    """原始层每个标的的日期覆盖（起始/结束/天数）。"""
    rows = []
    for symbol in list_symbols(provider, base):
        frame = read_bars(provider, symbol, base)
        if frame.empty:
            continue
        dates = frame["date"].astype(str).sort_values()
        rows.append(
            {
                "symbol": symbol,
                "start": dates.iloc[0],
                "end": dates.iloc[-1],
                "days": int(len(dates)),
            }
        )
    return pd.DataFrame(rows, columns=["symbol", "start", "end", "days"])
