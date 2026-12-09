from pathlib import Path

import pandas as pd

from tidequant.data.qlib_bin import field_path, read_header, read_values
from tidequant.data.raw_store import read_bars
from tidequant.data.sync import read_calendar

BASE = Path.home() / ".qlib" / "qlib_data"
RAW = Path.home() / ".qlib" / "tidequant_raw"
sym = "SH600036"

raw = read_bars("akshare_pit", sym, base=RAW)
raw["date"] = pd.to_datetime(raw["date"].astype(str))
raw = raw.set_index("date").sort_index()
raw_ret = (raw["close"].astype(float) * raw["factor"].astype(float)).pct_change().dropna()

d = BASE / "cn_data_pit"
cal = read_calendar(d)
head = read_header(field_path(d, sym, "close"))
close = read_values(field_path(d, sym, "close"))
factor = read_values(field_path(d, sym, "factor"))
idx = pd.to_datetime([cal[head + i] for i in range(len(close))])
ds_ret = pd.Series(close, index=idx).pct_change().dropna()

common = raw_ret.index.intersection(ds_ret.index)
a, b = raw_ret.reindex(common), ds_ret.reindex(common)
print(f"共同 {len(common)} 天，相关性 {a.corr(b):.4f}")
diff = (a - b).abs()
bad = diff[diff > 0.005]
print(f"日收益差异 > 0.5% 的天数: {len(bad)} / {len(common)}")
if len(bad):
    first = bad.index[0]
    print(f"\n第一个分歧日: {first.date()}")
    pos = common.get_loc(first)
    for day in common[max(0, pos - 3) : pos + 4]:
        print(f"  {day.date()}  raw={a.loc[day]:+.5f}  ds={b.loc[day]:+.5f}")
