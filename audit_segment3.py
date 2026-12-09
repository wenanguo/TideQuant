from pathlib import Path

import pandas as pd

from tidequant.data.audit import daily_returns

BASE = Path.home() / ".qlib" / "qlib_data"
cut = pd.Timestamp("2020-09-25")
for a_root, b_root in (("cn_data", "cn_data_mixed2"), ("cn_data_mixed2", "cn_data_pit")):
    print(f"\n=== {a_root} vs {b_root} ===")
    for sym in ("SH600036", "SH600000", "SH601318"):
        a = daily_returns(BASE / a_root, sym)
        b = daily_returns(BASE / b_root, sym)
        common = a.index.intersection(b.index)
        common = common[common > cut]
        if len(common) < 10:
            print(f"  {sym}: 共同 {len(common)} 天（跳过）")
            continue
        av, bv = a.reindex(common), b.reindex(common)
        print(f"  {sym}: 共同 {len(common)} 天 corr={av.corr(bv):.4f}  末日 {common[-1].date()}")
        print(f"      a 前3 {[round(float(x), 5) for x in av.head(3)]}")
        print(f"      b 前3 {[round(float(x), 5) for x in bv.head(3)]}")
