import numpy as np
import pandas as pd
import pytest

from tidequant.backtest import build_strategy_config
from tidequant.config import load_config


def _fake_pred(dates, insts):
    rows = []
    rng = np.random.default_rng(1)
    for d in dates:
        for i in insts:
            rows.append((i, d, float(rng.random())))
    s = pd.Series(
        [r[2] for r in rows],
        index=pd.MultiIndex.from_tuples([(r[0], r[1]) for r in rows], names=["instrument", "datetime"]),
    )
    return s


def test_strategy_config_contains_signal():
    cfg = load_config("configs/baseline_lightgbm.yaml")
    pred = _fake_pred([pd.Timestamp("2020-01-02")], ["SH600000", "SH600004"])
    out = build_strategy_config(cfg, pred)
    assert out["class"] == "TopkDropoutStrategy"
    assert out["kwargs"]["topk"] == cfg.strategy.kwargs["topk"]
    assert out["kwargs"]["signal"] is pred


def test_run_backtest_raises_on_empty_result(monkeypatch, tmp_path):
    import tidequant.backtest as bt
    from tidequant.runtime import DEFAULT_PROVIDER_URI, init_qlib

    if not (DEFAULT_PROVIDER_URI / "calendars" / "day.txt").exists():
        pytest.skip("本机无 qlib cn_data")
    init_qlib(DEFAULT_PROVIDER_URI, tmp_path / "cache")

    cfg = load_config("configs/baseline_lightgbm.yaml")
    pred = _fake_pred([pd.Timestamp("2020-01-02")], ["SH600000"])
    monkeypatch.setattr(bt, "_qlib_backtest", lambda **kwargs: ({}, {}))
    with pytest.raises(RuntimeError):
        bt.run_backtest(cfg, pred)


def test_backtest_time_range_excludes_untradable_last_day(tmp_path):
    """数据最后一个交易日没有次日价格，回测区间必须回退到倒数第二个交易日。

    用**日历的最后一天**构造（而不是写死日期），这样数据更新后测试依然成立。
    """
    from tidequant.backtest import backtest_time_range
    from tidequant.data.sync import read_calendar
    from tidequant.runtime import DEFAULT_PROVIDER_URI, init_qlib

    if not (DEFAULT_PROVIDER_URI / "calendars" / "day.txt").exists():
        pytest.skip("本机无 qlib cn_data")
    init_qlib(DEFAULT_PROVIDER_URI, tmp_path / "cache")

    calendar = read_calendar(DEFAULT_PROVIDER_URI)
    if not calendar:
        pytest.skip("本机无日历")
    last_day = calendar[-1]

    cfg = load_config("configs/baseline_lightgbm.yaml")
    # 取一段以最后一天结尾的区间（单日区间在数据末尾本就无效）
    begin = (pd.Timestamp(last_day) - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    cfg.segments.test = [begin, last_day]
    start, end = backtest_time_range(cfg)
    assert start == begin
    # 最后一天无法成交（没有次日价格）→ 必须回退
    assert end < last_day


def test_backtest_time_range_keeps_last_day_when_next_day_exists(tmp_path):
    from tidequant.backtest import backtest_time_range
    from tidequant.runtime import DEFAULT_PROVIDER_URI, init_qlib

    if not (DEFAULT_PROVIDER_URI / "calendars" / "day.txt").exists():
        pytest.skip("本机无 qlib cn_data")
    init_qlib(DEFAULT_PROVIDER_URI, tmp_path / "cache")

    cfg = load_config("configs/baseline_lightgbm.yaml")
    cfg.segments.test = ["2019-01-01", "2019-06-30"]
    start, end = backtest_time_range(cfg)
    assert start == "2019-01-01"
    assert end == "2019-06-28"


def test_positions_to_frame_drops_non_instrument_entries():
    from tidequant.backtest import positions_to_frame

    class FakePosition:
        position = {
            "cash": 100.0,
            "now_account_value": 1000.0,
            "SH600000": {"amount": 5.0},
        }

    frame = positions_to_frame({pd.Timestamp("2020-01-02"): FakePosition()})
    assert list(frame["instrument"]) == ["SH600000"]
    assert frame["amount"].iloc[0] == 5.0


def test_backtest_time_range_supports_valid_segment(tmp_path):
    from tidequant.backtest import backtest_time_range
    from tidequant.runtime import DEFAULT_PROVIDER_URI, init_qlib

    if not (DEFAULT_PROVIDER_URI / "calendars" / "day.txt").exists():
        pytest.skip("本机无 qlib cn_data")
    init_qlib(DEFAULT_PROVIDER_URI, tmp_path / "cache")

    cfg = load_config("configs/baseline_lightgbm.yaml")
    start, end = backtest_time_range(cfg, "valid")
    assert start == "2015-01-01"
    assert end < "2016-12-31"
