"""缓存目录的管理（查看体积、清理）。

背景：qlib 的特征缓存是「表达式 × 标的 × 日期区间」的落盘文件，
一个典型的 Alpha158 数据集约 2.9 GB。缓存**可随时重建**（慢一点，但结果相同），
所以它是最适合被清理的东西。

⚠ 之前为每个实验配独立的 ``cache_dir`` 会让同一份特征缓存被复制多份
（实测 17 份 ≈ 47 GB）。现在所有配置共用 ``.tidequant/cache`` ——
缓存键里含**日期区间**，不同窗口写不同文件，因此并发运行是安全的。
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path


def dir_size(path: Path) -> int:
    """目录占用字节数（不跟随符号链接）。"""
    total = 0
    if not path.exists():
        return 0
    for item in path.rglob("*"):
        try:
            if item.is_file():
                total += item.stat().st_size
        except OSError:
            continue
    return total


def format_size(size: float) -> str:
    """人类可读的体积。"""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


@dataclass
class CacheEntry:
    """一个缓存目录的信息。"""

    path: Path
    size: int
    n_files: int

    @property
    def size_text(self) -> str:
        return format_size(self.size)


def scan_caches(project_root: Path | None = None) -> list[CacheEntry]:
    """扫描项目下所有 qlib 缓存目录（``.tidequant/cache*``）。"""
    root = Path(project_root) if project_root is not None else Path.cwd()
    tidequant = root / ".tidequant"
    entries: list[CacheEntry] = []
    if not tidequant.is_dir():
        return entries
    for candidate in sorted(tidequant.glob("cache*")):
        if not candidate.is_dir():
            continue
        cache = candidate / "qlib_cache"
        target = cache if cache.is_dir() else candidate
        n_files = sum(1 for item in target.rglob("*") if item.is_file())
        entries.append(CacheEntry(path=candidate, size=dir_size(candidate), n_files=n_files))
    return entries


def clean_caches(project_root: Path | None = None, keep: int = 1) -> tuple[int, int]:
    """清理缓存目录，只保留体积最大的 ``keep`` 个。

    返回 ``(删除的目录数, 释放的字节数)``。
    """
    entries = scan_caches(project_root)
    if len(entries) <= keep:
        return (0, 0)
    entries.sort(key=lambda item: item.size, reverse=True)
    removed = 0
    freed = 0
    for entry in entries[keep:]:
        freed += entry.size
        shutil.rmtree(entry.path, ignore_errors=True)
        removed += 1
    return (removed, freed)
