"""原始层存储与 provider 可用性检测。"""

import pandas as pd
import pytest

from tidequant.data.base import Provider, ProviderError
from tidequant.data.providers import get_provider, list_providers
from tidequant.data.raw_store import append_market_slice, coverage, list_symbols, read_bars, write_bars


def _frame(dates, closes):
    return pd.DataFrame(
        {
            "date": dates,
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": [1000.0] * len(dates),
            "factor": [1.0] * len(dates),
        }
    )


def test_write_and_read_bars(tmp_path):
    write_bars("test", "SH600000", _frame(["2020-01-02"], [10.0]), base=tmp_path)
    frame = read_bars("test", "SH600000", base=tmp_path)
    assert len(frame) == 1
    assert frame["close"].iloc[0] == 10.0
    assert list_symbols("test", base=tmp_path) == ["SH600000"]


def test_write_bars_merges_and_dedupes(tmp_path):
    write_bars("test", "SH600000", _frame(["2020-01-02"], [10.0]), base=tmp_path)
    write_bars("test", "SH600000", _frame(["2020-01-02", "2020-01-03"], [99.0, 11.0]), base=tmp_path)
    frame = read_bars("test", "SH600000", base=tmp_path)
    assert len(frame) == 2
    # 重复日期以新数据为准
    assert frame[frame["date"] == "2020-01-02"]["close"].iloc[0] == 99.0


def test_append_market_slice_splits_by_symbol(tmp_path):
    slice_frame = pd.DataFrame(
        {
            "symbol": ["SH600000", "SZ000001"],
            "date": ["2020-01-02", "2020-01-02"],
            "open": [1.0, 2.0],
            "high": [1.0, 2.0],
            "low": [1.0, 2.0],
            "close": [1.0, 2.0],
            "volume": [10.0, 20.0],
        }
    )
    count = append_market_slice("test", slice_frame, base=tmp_path)
    assert count == 2
    assert set(list_symbols("test", base=tmp_path)) == {"SH600000", "SZ000001"}


def test_coverage_reports_ranges(tmp_path):
    write_bars("test", "SH600000", _frame(["2020-01-02", "2020-01-03"], [10.0, 11.0]), base=tmp_path)
    frame = coverage("test", base=tmp_path)
    assert frame.loc[0, "start"] == "2020-01-02"
    assert frame.loc[0, "end"] == "2020-01-03"
    assert frame.loc[0, "days"] == 2


def test_all_providers_report_availability_reason():
    """不可用的渠道必须给出可执行的原因（缺 pip 包 / 缺 token）。"""
    for provider in list_providers():
        ok, reason = provider.available()
        assert isinstance(ok, bool)
        assert reason
        if not ok:
            assert "pip install" in reason or "TUSHARE_TOKEN" in reason


def test_unknown_provider_raises():
    with pytest.raises(ProviderError):
        get_provider("nope")


def test_provider_symbol_normalization():
    assert Provider._normalize_symbol("600000") == "SH600000"
    assert Provider._normalize_symbol("000001") == "SZ000001"
    assert Provider._normalize_symbol("sh600000") == "SH600000"
    assert Provider._normalize_symbol("920000") == "BJ920000"
