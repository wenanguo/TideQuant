from pathlib import Path

import pandas as pd

from tidequant.data.qlib_bin import field_path, read_header, read_values
from tidequant.data.sync import read_calendar

BASE = Path.home() / ".qlib" / "qlib_data"
sym = "SH600036"


def series(root: str) -> pd.Series:
    d = BASE / root
    cal = read_calendar(d)
    head = read_header(field_path(d, sym, "close"))
    vals = read_values(field_path(d, sym, "close"))
    idx = pd.to_datetime([cal[head + i] for i in range(len(vals))])
    return pd.Series(vals, index=idx)


for root in ("cn_data", "cn_data_mixed2", "cn_data_pit"):
    s = series(root)
    seg = s[s.index >= "2020-09-20"]
    print(f"\n[{root}] 头部: {s.index[0].date()} 尾部: {s.index[-1].date()} 长度 {len(s)}")
    print(f"  2020-09-20 起前 6 行: {[round(float(x), 4) for x in seg.head(6)]}")
    print(f"  末 3 行: {[round(float(x), 4) for x in s.tail(3)]}")
