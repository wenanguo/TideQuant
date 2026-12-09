"""构造「正确对齐的混合口径」数据集。

1) 从 akshare_pit 原始层裁出 2020-09 之后的增量段（留出重叠日用于锚定）
2) 复制 cn_data（Yahoo 历史）→ cn_data_mixed2
3) 用修好的 sync 增量写入（按日历位置对齐）
"""

from pathlib import Path

import pandas as pd

from tidequant.data.raw_store import write_bars

RAW = Path.home() / ".qlib" / "tidequant_raw"
CUT = "2020-09-01"  # 留重叠

src = RAW / "akshare_pit" / "bars"
dst = RAW / "akshare_incr" / "bars"
dst.mkdir(parents=True, exist_ok=True)
n = 0
for csv in sorted(src.glob("*.csv")):
    frame = pd.read_csv(csv)
    frame["date"] = frame["date"].astype(str)
    keep = frame[frame["date"] >= CUT]
    if keep.empty:
        continue
    write_bars("akshare_incr", csv.stem, keep, base=RAW)
    n += 1
print(f"增量 provider: {n} 个标的，区间 {CUT} 起")
