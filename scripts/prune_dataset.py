"""清理 qlib 数据集里**非本口径的残留数据**。

背景：从旧数据集复制目录来重建时，``features/`` 里会留着几千只**旧口径**的股票，
而 ``instruments/all.txt`` 也还是旧的清单。实验只用 ``csi300`` 时不受影响，
但任何 ``universe=all`` 的实验都会拿到**混合口径**的数据 —— 正是我们要避免的。

用法::

    uv run python scripts/prune_dataset.py --provider-dir ~/.qlib/qlib_data/cn_data_pit
    uv run python scripts/prune_dataset.py --provider-dir ... --dry-run

规则：
- 保留 ``instruments/tidequant_synced_symbols.txt`` 里列出的标的（本数据集的 PIT 口径）；
- 删除 ``features/`` 里不在清单中的标的目录；
- 用保留下来的标的**重建** ``instruments/all.txt``（起止日期从 bin 头 + 日历推）；
- 空股票池文件（0 字节）直接删掉，避免被误当成有效成分表。
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tidequant.data.qlib_bin import read_header, read_values  # noqa: E402
from tidequant.data.sync import read_calendar, write_instruments  # noqa: E402

SYMBOLS_FILE = "tidequant_synced_symbols.txt"


def _symbol_range(root: Path, symbol: str, calendar: list[str]) -> tuple[str, str] | None:
    """从 bin 文件的头部推出该标的的起止日期。"""
    path = root / "features" / symbol.lower() / "close.day.bin"
    start = read_header(path)
    values = read_values(path)
    if start is None or len(values) == 0:
        return None
    end = start + len(values) - 1
    if start >= len(calendar) or end >= len(calendar):
        return None
    return calendar[start], calendar[end]


def main() -> int:
    parser = argparse.ArgumentParser(description="清理数据集里非本口径的残留")
    parser.add_argument("--provider-dir", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = Path(args.provider_dir).expanduser()
    symbols_file = root / SYMBOLS_FILE
    if not symbols_file.is_file():
        print(f"缺少 {symbols_file} , 不知道哪些标的是本口径，请先跑一次 `tq data sync`")
        return 1

    keep = {line.strip().lower() for line in symbols_file.read_text(encoding="utf-8").splitlines() if line.strip()}
    features = root / "features"
    present = {p.name.lower() for p in features.iterdir() if p.is_dir() and any(p.iterdir())}
    drop = sorted(present - keep)

    print(f"保留 {len(keep)} 只（同步清单），features 里有 {len(present)} 只, 待删 {len(drop)} 只")
    if args.dry_run:
        for name in drop[:10]:
            print(f"  - {name}")
        return 0

    for name in drop:
        shutil.rmtree(features / name, ignore_errors=True)
    print(f"已删除 {len(drop)} 只残留标的")

    calendar = read_calendar(root)
    instruments: dict[str, tuple[str, str]] = {}
    for name in sorted(keep & present):
        span = _symbol_range(root, name, calendar)
        if span is not None:
            instruments[name.upper()] = span
    write_instruments(root, instruments)
    print(f"已重建 instruments/all.txt（{len(instruments)} 只）")

    for pool in ("csi100.txt", "csi300.txt", "csi500.txt"):
        path = root / "instruments" / pool
        if path.is_file() and path.stat().st_size == 0:
            path.unlink()
            print(f"已删除空股票池文件 {pool}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
