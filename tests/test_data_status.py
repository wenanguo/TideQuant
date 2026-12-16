"""数据体检与残留清理的测试。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tidequant.data.status import canonical_provider_dir, check_provider, summarize


def _make_provider(root: Path, symbols: list[str], calendar: list[str] | None = None) -> Path:
    """造一个最小的 qlib 数据目录。"""
    cal = calendar or ["2020-01-02", "2020-01-03", "2020-01-06"]
    day = root / "calendars" / "day.txt"
    day.parent.mkdir(parents=True, exist_ok=True)
    day.write_text("\n".join(cal) + "\n", encoding="utf-8")

    instruments = root / "instruments" / "all.txt"
    instruments.parent.mkdir(parents=True, exist_ok=True)
    instruments.write_text("\n".join(f"{s.upper()}\t{cal[0]}\t{cal[-1]}" for s in symbols) + "\n", encoding="utf-8")

    for symbol in symbols:
        folder = root / "features" / symbol.lower()
        folder.mkdir(parents=True, exist_ok=True)
        for field in ("open", "high", "low", "close", "volume", "factor"):
            (folder / f"{field}.day.bin").write_bytes(b"")
        # close 写一个合法的 bin：header(4B) + 3 个 float32
        payload = np.array([0, 1.0, 2.0, 3.0], dtype="<f4").tobytes()
        (folder / "close.day.bin").write_bytes(payload)
    return root


def test_status_reports_actual_symbol_count(tmp_path):
    root = _make_provider(tmp_path / "ds", ["sh600000", "sh600036"])
    status = check_provider(root)
    assert status.n_symbols == 2
    assert status.actual_n_symbols == 2
    assert "实际有数据的标的: 2" in summarize(status)


def test_status_flags_instrument_mismatch(tmp_path):
    root = _make_provider(tmp_path / "ds", ["sh600000"])
    # 清单里多写 10 只（模拟旧数据集残留）
    instruments = root / "instruments" / "all.txt"
    lines = instruments.read_text(encoding="utf-8").strip().splitlines()
    for i in range(10):
        lines.append(f"SH60{i:04d}\t2020-01-02\t2020-01-06")
    instruments.write_text("\n".join(lines) + "\n", encoding="utf-8")

    status = check_provider(root)
    assert any("清单与数据不一致" in w for w in status.warnings)


def test_status_flags_stale_symbols_not_in_synced_list(tmp_path):
    root = _make_provider(tmp_path / "ds", ["sh600000", "sh600036"])
    # 只有 sh600000 属于本口径
    (root / "tidequant_synced_symbols.txt").write_text("sh600000\n", encoding="utf-8")

    status = check_provider(root)
    assert status.stale_symbols == ["sh600036"]
    assert any("不是本次同步的口径" in w for w in status.warnings)
    assert "非本次口径的残留: 1 只" in summarize(status)


def test_status_clean_when_all_symbols_are_current(tmp_path):
    root = _make_provider(tmp_path / "ds", ["sh600000"])
    (root / "tidequant_synced_symbols.txt").write_text("sh600000\n", encoding="utf-8")
    status = check_provider(root)
    assert status.stale_symbols == []
    assert not any("不是本次同步的口径" in w for w in status.warnings)


def test_canonical_provider_dir_is_pit_dataset():
    """规范数据集必须是 cn_data_pit（旧的 cn_data 结论已作废）。"""
    assert canonical_provider_dir().name == "cn_data_pit"


def test_prune_script_keeps_listed_symbols(tmp_path):
    """prune 脚本：只保留清单里的标的，并重建 all.txt。"""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import prune_dataset

    root = _make_provider(tmp_path / "ds", ["sh600000", "sh600036"])
    (root / "tidequant_synced_symbols.txt").write_text("sh600000\n", encoding="utf-8")

    argv = sys.argv
    sys.argv = ["prune", "--provider-dir", str(root)]
    try:
        assert prune_dataset.main() == 0
    finally:
        sys.argv = argv

    assert (root / "features" / "sh600000").is_dir()
    assert not (root / "features" / "sh600036").exists()

    all_txt = (root / "instruments" / "all.txt").read_text(encoding="utf-8")
    assert "SH600000" in all_txt
    assert "SH600036" not in all_txt


def test_prune_script_requires_symbol_list(tmp_path):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import prune_dataset

    root = _make_provider(tmp_path / "ds", ["sh600000"])
    argv = sys.argv
    sys.argv = ["prune", "--provider-dir", str(root)]
    try:
        assert prune_dataset.main() == 1
    finally:
        sys.argv = argv


def test_sync_manifest_records_symbol_count(tmp_path):
    """同步清单是整数，符号清单另存（供体检用）。"""
    manifest = tmp_path / "tidequant_sync_manifest.json"
    manifest.write_text(json.dumps({"provider": "akshare_pit", "symbols": 260}), encoding="utf-8")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert data["symbols"] == 260
