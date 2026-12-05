import pandas as pd
import pytest


def _fake_signal():
    idx = pd.MultiIndex.from_tuples(
        [("SH600000", pd.Timestamp("2020-01-02")), ("SH600004", pd.Timestamp("2020-01-02"))],
        names=["instrument", "datetime"],
    )
    return pd.Series([0.1, 0.2], index=idx)


def test_periodic_strategy_gates_on_period():
    from tidequant.strategy import PeriodicTopkStrategy

    strategy = PeriodicTopkStrategy(topk=20, n_drop=20, period=4, signal=_fake_signal())
    assert strategy.should_rebalance(0) is True
    assert strategy.should_rebalance(1) is False
    assert strategy.should_rebalance(3) is False
    assert strategy.should_rebalance(4) is True
    assert strategy.should_rebalance(8) is True


def test_periodic_strategy_rejects_invalid_period():
    from tidequant.strategy import PeriodicTopkStrategy

    with pytest.raises(ValueError):
        PeriodicTopkStrategy(topk=20, n_drop=20, period=0, signal=_fake_signal())


def test_periodic_strategy_is_a_topl_strategy():
    from qlib.contrib.strategy import TopkDropoutStrategy

    from tidequant.strategy import PeriodicTopkStrategy

    assert issubclass(PeriodicTopkStrategy, TopkDropoutStrategy)


def test_periodic_strategy_forces_full_rebalance():
    """周期重排即整体重排：n_drop 固定等于 topk。"""
    from tidequant.strategy import PeriodicTopkStrategy

    strategy = PeriodicTopkStrategy(topk=30, n_drop=5, period=2, signal=_fake_signal())
    assert strategy.n_drop == 30
    assert strategy.topk == 30
