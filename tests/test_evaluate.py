import numpy as np
import pandas as pd
import pytest

from tidequant.evaluate import align_pred_label, ic_series, signal_metrics


def _frames(n_days=20, n_inst=5, seed=0):
    rng = np.random.default_rng(seed)
    insts = [f"SH{600000 + i}" for i in range(n_inst)]
    rows = []
    for d in range(n_days):
        day = pd.Timestamp("2020-01-01") + pd.Timedelta(days=d)
        for i in insts:
            rows.append((i, day, rng.normal(), rng.normal()))
    df = pd.DataFrame(rows, columns=["instrument", "datetime", "pred", "label"])
    df = df.set_index(["instrument", "datetime"])
    return df["pred"], df["label"]


def test_align_accepts_datetime_first_index():
    pred, label = _frames()
    label_rev = label.copy()
    label_rev.index = label_rev.index.swaplevel(0, 1)
    out = align_pred_label(pred, label_rev)
    assert len(out) == len(pred)
    assert list(out.index.names) == ["instrument", "datetime"]


def test_ic_series_is_perfectly_correlated_for_linear_relation():
    pred, _ = _frames()
    label = pred * 2 + 1
    ic = ic_series(pred, label)
    assert len(ic) == 20
    assert np.allclose(ic.dropna().values, 1.0)


def test_ic_series_constant_prediction_gives_nan():
    pred, label = _frames()
    ic = ic_series(pd.Series(1.0, index=pred.index), label)
    assert ic.isna().all()


def test_signal_metrics_none_when_no_valid_ic():
    pred, label = _frames()
    metrics = signal_metrics(pd.Series(1.0, index=pred.index), label)
    assert metrics["ic_mean"] is None
    assert metrics["icir"] is None
    assert metrics["n_days"] == 20
    assert metrics["n_valid_days"] == 0


def test_signal_metrics_computes_icir():
    pred, label = _frames()
    metrics = signal_metrics(pred, label)
    assert metrics["n_days"] == 20
    assert metrics["n_valid_days"] == 20
    assert -1.0 <= metrics["ic_mean"] <= 1.0
    assert metrics["icir"] is not None


def test_portfolio_metrics_uses_return_column():
    from tidequant.evaluate import portfolio_metrics

    idx = pd.date_range("2020-01-01", periods=10, freq="B")
    df = pd.DataFrame(
        {"return": [0.01] * 10, "bench": [0.0] * 10, "account": [1e9] * 10},
        index=idx,
    )
    metrics = portfolio_metrics(df)
    assert metrics["annualized_return"] == pytest.approx(0.01 * 238)
    assert metrics["max_drawdown"] == pytest.approx(0.0)
    assert metrics["information_ratio"] > 0
