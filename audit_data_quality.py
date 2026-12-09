"""数据质量审计：统一数据集（AKShare 口径）与 qlib 官方口径（Yahoo）的差异量化。

注意：两边都必须用 datetime 索引，否则交集为空（之前误报过一次）。
"""

from pathlib import Path

import pandas as pd

from tidequant.data.qlib_bin import field_path, read_header, read_values
from tidequant.data.sync import read_calendar

BASE = Path.home() / ".qlib" / "qlib_data"


def daily_returns(root: str, symbol: str) -> pd.Series:
    d = BASE / root
    cal = read_calendar(d)
    head = read_header(field_path(d, symbol, "close"))
    close = read_values(field_path(d, symbol, "close"))
    if len(close) == 0:
        return pd.Series(dtype=float)
    idx = pd.to_datetime([cal[head + i] for i in range(len(close))])
    return pd.Series(close, index=idx).pct_change().dropna()


def main() -> None:
    instruments = (BASE / "cn_data" / "instruments" / "csi300.txt").read_text(encoding="utf-8").splitlines()
    symbols = [line.split("\t")[0] for line in instruments if line.strip()]

    rows = []
    for symbol in symbols:
        old = daily_returns("cn_data", symbol)
        new = daily_returns("cn_data_pit", symbol)
        if len(old) < 200 or len(new) < 200:
            continue
        common = old.index.intersection(new.index)
        if len(common) < 200:
            continue
        o, n = old.reindex(common), new.reindex(common)
        rows.append({"symbol": symbol, "corr": float(o.corr(n)), "n": len(common)})

    frame = pd.DataFrame(rows)
    print(f"可比较标的: {len(frame)}")
    print("\n日收益相关系数分布（Yahoo 官方 vs 统一数据集）:")
    for q in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95):
        print(f"  {int(q * 100):>3}% 分位: {frame['corr'].quantile(q):.4f}")
    for thr in (0.9, 0.7, 0.5, 0.0):
        n = int((frame["corr"] < thr).sum())
        print(f"  相关性 < {thr}: {n}/{len(frame)} ({n / len(frame):.1%})")
    print("\n差异最大的 8 只:")
    print(frame.nsmallest(8, "corr").to_string(index=False))


if __name__ == "__main__":
    main()
