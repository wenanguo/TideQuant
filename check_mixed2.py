from pathlib import Path

import qlib
from qlib.data import D

for name in ("cn_data", "cn_data_mixed2", "cn_data_pit"):
    uri = str(Path.home() / ".qlib" / "qlib_data" / name)
    qlib.init(provider_uri=uri, region="cn", kernels=1, local_cache_path=str(Path(".tidequant/probe_cache").resolve()))
    df = D.features(["SH600036"], ["$close", "$factor"], start_time="2008-01-01", end_time="2014-12-31")
    print(
        f"[{name}] 行数 {len(df)}, NaN(close) {int(df['$close'].isna().sum())}, 首行 {df.index[0]}, 末行 {df.index[-1]}"
    )
    df2 = D.features(["SH600036"], ["$close"], start_time="2017-01-01", end_time="2026-12-01")
    print(f"    2017+ 行数 {len(df2)}, NaN {int(df2['$close'].isna().sum())}")
