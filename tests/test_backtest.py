import numpy as np
import pandas as pd
import pytest

from tidequant.backtest import build_strategy_config, run_backtest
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
    assert out["kwargs"]["topk"] == 50
    assert out["kwargs"]["signal"] is pred


def test_run_backtest_raises_on_empty_result(monkeypatch):
    import tidequant.backtest as bt

    cfg = load_config("configs/baseline_lightgbm.yaml")
    pred = _fake_pred([pd.Timestamp("2020-01-02")], ["SH600000"])
    monkeypatch.setattr(bt, "_qlib_backtest", lambda **kwargs: ({}, {}))
    with pytest.raises(RuntimeError):
        bt.run_backtest(cfg, pred)
