"""数据集一致性审计的测试。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tidequant.data.audit import audit_datasets, format_audit
from tidequant.data.qlib_bin import field_path, write_field


def _make_dataset(root: Path, symbol: str, closes: list[float], start_index: int = 0) -> None:
    (root / "calendars").mkdir(parents=True, exist_ok=True)
    (root / "instruments").mkdir(parents=True, exist_ok=True)
    days = pd.bdate_range("2020-01-02", periods=len(closes) + 5)
    calendar = [d.strftime("%Y-%m-%d") for d in days]
    (root / "calendars" / "day.txt").write_text("\n".join(calendar) + "\n", encoding="utf-8")
    (root / "instruments" / "csi300.txt").write_text(f"{symbol}\t2020-01-02\t2020-12-31\n", encoding="utf-8")
    values = np.asarray(closes, dtype="float32")
    write_field(field_path(root, symbol, "close"), start_index, values)


def test_audit_detects_identical_datasets(tmp_path):
    base = tmp_path / "a"
    other = tmp_path / "b"
    closes = list(np.linspace(10, 12, 300))
    _make_dataset(base, "SH600000", closes)
    _make_dataset(other, "SH600000", closes)
    result = audit_datasets(base, other, symbols=["SH600000"])
    assert result.n == 1
    assert result.rows[0].corr == pytest.approx(1.0, abs=1e-6)
    assert result.summary()["negative"] == 0


def test_audit_flags_misaligned_dataset(tmp_path):
    """写入错位（整体平移一天）时相关性会掉到 0 附近并被提示。"""
    base = tmp_path / "a"
    other = tmp_path / "b"
    rng = np.random.default_rng(0)
    closes = list(10 + np.cumsum(rng.normal(0, 0.02, 300)))
    _make_dataset(base, "SH600000", closes)
    _make_dataset(other, "SH600000", closes[1:] + closes[-1:])
    result = audit_datasets(base, other, symbols=["SH600000"])
    assert result.n == 1
    assert result.rows[0].corr < 0.5
    assert "错位" in format_audit(result)


def test_audit_skips_symbols_with_short_history(tmp_path):
    base = tmp_path / "a"
    other = tmp_path / "b"
    _make_dataset(base, "SH600000", list(np.linspace(10, 12, 20)))
    _make_dataset(other, "SH600000", list(np.linspace(10, 12, 20)))
    result = audit_datasets(base, other, symbols=["SH600000"])
    assert result.n == 0
    assert result.summary() == {}


def test_audit_reads_universe_from_instrument_file(tmp_path):
    base = tmp_path / "a"
    other = tmp_path / "b"
    closes = list(np.linspace(10, 12, 300))
    _make_dataset(base, "SH600000", closes)
    _make_dataset(other, "SH600000", closes)
    result = audit_datasets(base, other)
    assert result.n == 1
    assert pd.Series([r.corr for r in result.rows]).notna().all()
