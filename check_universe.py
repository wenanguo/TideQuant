from pathlib import Path

import qlib
from qlib.data import D

for name in ("cn_data", "cn_data_mixed2", "cn_data_pit"):
    uri = str(Path.home() / ".qlib" / "qlib_data" / name)
    qlib.init(provider_uri=uri, region="cn", kernels=1, local_cache_path=str(Path(".tidequant/probe_cache").resolve()))
    syms = [
        s.split("\t")[0]
        for s in (Path(uri) / "instruments" / "csi300.txt").read_text(encoding="utf-8").splitlines()
        if s.strip()
    ]
    df = D.features(syms, ["$close"], start_time="2008-01-01", end_time="2014-12-31")
    per = df["$close"].notna().groupby(level=0).sum()
    print(
        f"[{name}] 标的 {len(syms)} | 行 {len(df)} | 有效标的 {int((per > 100).sum())} | 全空标的 {int((per == 0).sum())} | 中位有效天数 {int(per.median())}"
    )
