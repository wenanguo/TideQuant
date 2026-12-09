"""校验重建后的混合口径数据集：增量段（2020-09 之后）是否与 AKShare 一致。"""

from pathlib import Path

import pandas as pd

from tidequant.data.audit import daily_returns

BASE = Path.home() / ".qlib" / "qlib_data"
symbols = [
    line.split("\t")[0]
    for line in (BASE / "cn_data" / "instruments" / "csi300.txt").read_text(encoding="utf-8").splitlines()
    if line.strip()
]
cut = pd.Timestamp("2020-09-25")
for other in ("cn_data_pit",):
    rows = []
    for sym in symbols:
        old = daily_returns(BASE / "cn_data", sym)
        new = daily_returns(BASE / other, sym)
        if len(old) < 50 or len(new) < 50:
            continue
        common = old.index.intersection(new.index)
        common = common[common > cut]
        if len(common) < 50:
            continue
        a, b = old.reindex(common), new.reindex(common)
        rows.append({"symbol": sym, "corr": float(a.corr(b)), "n": len(common)})
    frame = pd.DataFrame(rows)
    print(f"[{other}] 2020-09 之后可比较标的: {len(frame)}")
    if len(frame):
        print(f"  相关性中位数: {frame['corr'].median():.4f}")
        for thr in (0.9, 0.5, 0.0):
            n = int((frame["corr"] < thr).sum())
            print(f"    < {thr}: {n}/{len(frame)} ({n / len(frame):.1%})")
