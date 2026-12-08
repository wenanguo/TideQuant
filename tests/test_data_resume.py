"""原始层覆盖判断与成分股存取（断点续跑依赖）。"""

import pandas as pd

from tidequant.data.raw_store import (
    already_covered,
    read_constituents,
    write_bars,
    write_constituents,
)


def _frame(dates):
    return pd.DataFrame(
        {
            "date": dates,
            "open": [1.0] * len(dates),
            "high": [1.0] * len(dates),
            "low": [1.0] * len(dates),
            "close": [1.0] * len(dates),
            "volume": [1.0] * len(dates),
            "factor": [1.0] * len(dates),
        }
    )


def test_already_covered_true_when_range_inside(tmp_path):
    write_bars("test", "SH600000", _frame(["2020-01-02", "2021-01-04"]), base=tmp_path)
    assert already_covered("test", "SH600000", "2020-01-02", "2021-01-04", base=tmp_path) is True


def test_already_covered_false_when_end_missing(tmp_path):
    write_bars("test", "SH600000", _frame(["2020-01-02"]), base=tmp_path)
    assert already_covered("test", "SH600000", "2020-01-02", "2021-01-04", base=tmp_path) is False


def test_already_covered_false_when_symbol_missing(tmp_path):
    assert already_covered("test", "SH600999", "2020-01-02", "2021-01-04", base=tmp_path) is False


def test_constituents_round_trip(tmp_path):
    write_constituents("test", "000300", ["SH600000", "SZ000001"], base=tmp_path)
    assert read_constituents("test", "000300", base=tmp_path) == ["SH600000", "SZ000001"]
    assert read_constituents("test", "000905", base=tmp_path) == []
