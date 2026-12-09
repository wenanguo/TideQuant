"""qlib 二进制格式的读写。

格式（由 qlib 源码 ``qlib/data/storage/file_storage.py::FileFeatureStorage`` 实证确认）：

每个字段文件（如 ``features/sh600000/close.day.bin``）：

.. code-block:: text

    [起始 calendar 索引 float32][每个交易日一个 float32 值 ...]

- 首行 4 字节是**起始行索引**，不是数据；
- 其后每个交易日一个 float32，**单列**；
- 写入规则与 qlib 一致：
  - 文件不存在 → 写 ``[start_index] + values``
  - 新数据起始索引 > 现有末尾 → 追加 ``[nan × (start - end - 1)] + values``
  - 区间重叠 → 合并重写（新数据优先）
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# qlib 的字段顺序（dump_bin 默认）
QLIB_FIELDS = ("open", "high", "low", "close", "volume", "factor", "change")


def read_header(path: Path) -> int | None:
    """读取文件的起始 calendar 索引；文件不存在返回 None。"""
    path = Path(path)
    if not path.is_file():
        return None
    with path.open("rb") as fp:
        raw = fp.read(4)
    if len(raw) < 4:
        return None
    return int(np.frombuffer(raw, dtype="<f")[0])


def read_values(path: Path) -> np.ndarray:
    """读取字段文件中的全部数值（不含 header）。"""
    path = Path(path)
    if not path.is_file():
        return np.empty(0, dtype=np.float32)
    raw = np.fromfile(path, dtype="<f")
    if len(raw) == 0:
        return np.empty(0, dtype=np.float32)
    return raw[1:]


def write_field(path: Path, start_index: int, values: np.ndarray) -> Path:
    """把一段数据写进字段文件（增量追加 / 重叠重写）。

    参数
    ----
    path : 字段文件路径
    start_index : 这段数据在日历中的起始行索引
    values : 与日历对齐的数值（长度 = 该段覆盖的交易日数）
    """
    path = Path(path)
    values = np.asarray(values, dtype="<f")
    if values.size == 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)

    if not path.is_file():
        with path.open("wb") as fp:
            np.hstack([start_index, values]).astype("<f").tofile(fp)
        return path

    old_values = read_values(path)
    old_start = read_header(path) or 0
    old_end = old_start + len(old_values)  # 末尾索引（开区间上界）

    if start_index > old_end:
        # 纯追加：中间缺的日子用 nan 占位（old_end 是开区间上界）
        gap = np.full(start_index - old_end, np.nan, dtype="<f")
        with path.open("ab+") as fp:
            np.hstack([gap, values]).astype("<f").tofile(fp)
        return path

    # 有重叠（或新数据更早）→ 合并重写（新数据优先）
    start = min(old_start, start_index)
    end = max(old_end, start_index + len(values))
    merged = np.full(end - start, np.nan, dtype="<f")
    if len(old_values):
        merged[old_start - start : old_start - start + len(old_values)] = old_values
    merged[start_index - start : start_index - start + len(values)] = values
    with path.open("wb") as fp:
        np.hstack([start, merged]).astype("<f").tofile(fp)
    return path


def field_path(provider_dir: Path, symbol: str, field: str, freq: str = "day") -> Path:
    """字段文件路径：``features/<symbol 小写>/<field>.<freq>.bin``。"""
    return Path(provider_dir) / "features" / symbol.lower() / f"{field}.{freq}.bin"
