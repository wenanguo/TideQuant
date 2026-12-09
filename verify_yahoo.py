"""验证 qlib 官方数据（Yahoo adjclose）的日收益是否与 AKShare hfq 一致。"""

from pathlib import Path

import akshare as ak
import pandas as pd

from tidequant.data.qlib_bin import field_path, read_header, read_values
from tidequant.data.sync import read_calendar

BASE = Path.home() / ".qlib" / "qlib_data"


def qlib_series(root: str, symbol: str) -> pd.Series:
    d = BASE / root
    cal = read_calendar(d)
    head = read_header(field_path(d, symbol, "close"))
    close = read_values(field_path(d, symbol, "close"))
    idx = pd.to_datetime([cal[head + i] for i in range(len(close))])
    return pd.Series(close, index=idx)


for symbol, sina in (("SH600036", "sh600036"), ("SH600000", "sh600000")):
    yahoo = qlib_series("cn_data", symbol)
    yahoo_ret = yahoo.pct_change().dropna()

    hfq = ak.stock_zh_a_hist_sina(symbol=sina, period="daily", start_date="19900101", end_date="20991231", adjust="hfq")
    hfq["date"] = pd.to_datetime(hfq["date"].astype(str))
    hfq = hfq.set_index("date").sort_index()
    aks_ret = hfq["close"].astype(float).pct_change().dropna()

    common = yahoo_ret.index.intersection(aks_ret.index)
    a, b = yahoo_ret.reindex(common), aks_ret.reindex(common)
    print(f"\n=== {symbol}（共同 {len(common)} 天）===")
    print(f"  Yahoo(qlib $close) vs AKShare(hfq) 日收益相关性: {a.corr(b):.4f}")
    print(f"  各自 std: {a.std():.5f} / {b.std():.5f}")
    sel = a.index[a.index.year == 2014]
    if len(sel):
        print(f"  2014 年累计: Yahoo {a[sel].sum():+.4f}  AKShare {b[sel].sum():+.4f}")
        print(f"  2014 首日: Yahoo {yahoo.loc[sel[0]]:.4f} | AKShare {hfq['close'].loc[sel[0]]:.4f}")
        print(f"  2014 末日: Yahoo {yahoo.loc[sel[-1]]:.4f} | AKShare {hfq['close'].loc[sel[-1]]:.4f}")
