from pathlib import Path

from tidequant.data.sync import read_instruments

d = Path.home() / ".qlib" / "qlib_data" / "cn_data_mixed2"
print("all.txt 条数:", len(read_instruments(d)))
p = d / "instruments" / "csi300.txt"
print("csi300.txt 大小:", p.stat().st_size)
# 模拟：读 csi300.txt（当前为空）→ entries
entries = read_instruments(p)
print("read_instruments(csi300 路径) 条数:", len(entries))
