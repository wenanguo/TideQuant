"""真实端到端验证：抓取 → 原始层 → 同步进 qlib 目录副本 → 用 qlib 读出来核对。"""

import shutil
import sys
from pathlib import Path

import numpy as np

from tidequant.data.qlib_bin import field_path, read_values
from tidequant.data.sync import sync_provider, verify_provider

SRC = Path.home() / ".qlib" / "qlib_data" / "cn_data"
COPY = Path.home() / ".qlib" / "qlib_data" / "cn_data_test_copy"
SYMBOL = "SH600000"


def main() -> int:
    if COPY.exists():
        shutil.rmtree(COPY)
    print(f"复制 qlib 数据目录 → {COPY}（{sum(f.stat().st_size for f in SRC.rglob('*.bin')) / 1e6:.0f} MB）")
    shutil.copytree(SRC, COPY)

    print("\n同步前：")
    values = read_values(field_path(COPY, SYMBOL, "close"))
    print(f"  {SYMBOL} close 行数={len(values)} 末值={values[-1]:.6f}")

    result = sync_provider("akshare", COPY)
    print("\n同步结果：")
    print(f"  标的={result.symbols} 写入行数={result.rows_written} 日历新增={result.calendar_added}")
    print(f"  备份={len(result.backed_up)} 跳过={len(result.skipped)} 错误={result.errors}")
    for warning in result.warnings:
        print(f"  ⚠ {warning}")

    print("\n同步后：")
    values = read_values(field_path(COPY, SYMBOL, "close"))
    factors = read_values(field_path(COPY, SYMBOL, "factor"))
    print(f"  {SYMBOL} close 行数={len(values)}")
    print(f"  末尾 5 个 close: {values[-5:]}")
    print(f"  末尾 5 个 factor: {factors[-5:]}")
    # 拼接处连续性：相邻两行的比值不应出现异常跳变
    tail = values[-10:]
    ratios = tail[1:] / tail[:-1]
    print(f"  末尾 10 行的日比值: {np.round(ratios, 4)}")

    verify = verify_provider(COPY, sample=3)
    print(f"\n校验: ok={verify['ok']} 日历={verify['n_calendar']} 标的={verify['n_symbols']}")
    for issue in verify["issues"]:
        print(f"  ✗ {issue}")

    print("\n用 qlib 自己的读取器核对：")
    import qlib

    qlib.init(provider_uri=str(COPY), region="cn")
    from qlib.data import D

    df = D.features([SYMBOL], ["$close", "$volume", "$factor"], start_time="2020-09-20", end_time="2020-10-20")
    print(df.to_string())

    shutil.rmtree(COPY)
    print("\n已清理测试副本")
    return 0


if __name__ == "__main__":
    sys.exit(main())
