"""缓存管理的测试。"""

from __future__ import annotations

from pathlib import Path

from tidequant.data.cache_admin import clean_caches, dir_size, format_size, scan_caches


def _make_cache(root: Path, name: str, files: int, size_kb: int) -> Path:
    cache = root / ".tidequant" / name / "qlib_cache"
    cache.mkdir(parents=True, exist_ok=True)
    for index in range(files):
        (cache / f"f{index}.pkl").write_bytes(b"x" * (size_kb * 1024))
    return cache


def test_dir_size_and_format():
    root = Path("/tmp/tq_cache_test")
    target = _make_cache(root, "cache_a", 2, 10)
    assert dir_size(target) == 2 * 10 * 1024
    assert format_size(1024 * 1024 * 3) == "3.0 MB"


def test_scan_caches_lists_all(tmp_path):
    _make_cache(tmp_path, "cache_a", 1, 1)
    _make_cache(tmp_path, "cache_b", 2, 1)
    entries = scan_caches(tmp_path)
    assert len(entries) == 2
    assert all(item.n_files >= 1 for item in entries)


def test_clean_caches_keeps_largest(tmp_path):
    _make_cache(tmp_path, "cache_small", 1, 1)
    _make_cache(tmp_path, "cache_big", 5, 10)
    _make_cache(tmp_path, "cache_mid", 2, 5)
    removed, freed = clean_caches(tmp_path, keep=1)
    assert removed == 2
    assert freed > 0
    remaining = scan_caches(tmp_path)
    assert len(remaining) == 1
    assert remaining[0].path.name == "cache_big"


def test_clean_caches_noop_when_few(tmp_path):
    _make_cache(tmp_path, "cache_only", 1, 1)
    removed, freed = clean_caches(tmp_path, keep=1)
    assert removed == 0
    assert freed == 0
    assert len(scan_caches(tmp_path)) == 1


def test_scan_caches_empty_project(tmp_path):
    assert scan_caches(tmp_path) == []
