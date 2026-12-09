"""验证 PIT 因子构造：P×f 的日收益应与 AKShare 的 hfq 日收益几乎相等。

后复权价的后复权水平 = 原始价 × 累计因子；只要因子对，
「P×f」的**日收益**就等于 hfq 的日收益（水平差一个常数）。
"""

from pathlib import Path

import akshare as ak

from tidequant.data.raw_store import read_bars

root = Path.home() / ".qlib" / "tidequant_raw"
for symbol, sina in (("SH600036", "sh600036"), ("SH600000", "sh600000")):
    raw = read_bars("akshare_pit", symbol, base=root)
    raw["date"] = raw["date"].astype(str)
    raw = raw.set_index("date")
    mine = (raw["close"].astype(float) * raw["factor"].astype(float)).pct_change().dropna()

    hfq = ak.stock_zh_a_hist_sina(symbol=sina, period="daily", start_date="19900101", end_date="20991231", adjust="hfq")
    hfq["date"] = hfq["date"].astype(str)
    hfq = hfq.set_index("date").sort_index()
    theirs = hfq["close"].astype(float).pct_change().dropna()

    common = mine.index.intersection(theirs.index)
    a, b = mine.reindex(common), theirs.reindex(common)
    print(f"\n=== {symbol} （共同 {len(common)} 天）===")
    print(f"  我的 P×f 日收益 vs AKShare hfq 日收益 相关性: {a.corr(b):.4f}")
    print(f"  两者日收益差（绝对值均值）: {float((a - b).abs().mean()):.6f}")
    print(f"  我的日收益 std {a.std():.5f} | AKShare hfq 日收益 std {b.std():.5f}")
    diff = (a - b).abs().sort_values(ascending=False)
    print("  差异最大的 5 天:")
    for day in diff.index[:5]:
        print(
            f"    {day.date()}  mine={a.loc[day]:+.4f}  hfq={b.loc[day]:+.4f}  raw_close={raw['close'].loc[day]:.3f} factor={raw['factor'].loc[day]:.6f}"
        )
