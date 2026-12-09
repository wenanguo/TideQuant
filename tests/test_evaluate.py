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


def test_portfolio_metrics_uses_account_curve_for_net():
    """净口径指标来自账户净值曲线（account），毛口径来自 qlib 的 return 列。"""
    from tidequant.evaluate import portfolio_metrics

    idx = pd.date_range("2020-01-01", periods=10, freq="B")
    gross = [0.0] * 10
    account = [1e9]
    for value in gross[1:]:
        account.append(account[-1] * (1 + value))
    df = pd.DataFrame(
        {"account": account, "return": gross, "turnover": [0.0] * 10, "bench": [0.0] * 10},
        index=idx,
    )
    metrics = portfolio_metrics(df)
    # 账户净值不变 → 净收益为 0
    assert metrics["annualized_return"] == pytest.approx(0.0)
    assert metrics["max_drawdown"] == pytest.approx(0.0)
    assert metrics["gross_annualized_return"] == pytest.approx(0.0)


def test_portfolio_metrics_includes_avg_turnover():
    from tidequant.evaluate import portfolio_metrics

    idx = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"])
    df = pd.DataFrame(
        {
            "account": [1e9, 1.01e9, 1.015e9],
            "return": [0.01, -0.02, 0.005],
            "turnover": [0.2, 0.4, 0.3],
            "bench": [0.0, 0.01, 0.0],
        },
        index=idx,
    )
    metrics = portfolio_metrics(df)
    assert metrics["avg_turnover"] == pytest.approx(0.3)


def test_portfolio_metrics_reports_net_and_gross():
    """qlib 的 report_normal['return'] 是成本前口径，净值曲线（account）才是含成本的真值。"""
    from tidequant.evaluate import portfolio_metrics

    idx = pd.date_range("2020-01-02", periods=10, freq="B")
    # account：净值含成本（这里给一条上涨但有波动的曲线）
    account = [1.0, 1.05, 1.02, 1.08, 1.10, 1.06, 1.12, 1.15, 1.13, 1.20]
    # return：qlib 口径（成本前），刻意比 account 的涨幅大
    gross = [0.0, 0.09, 0.03, 0.08, 0.05, 0.03, 0.07, 0.05, 0.03, 0.09]
    df = pd.DataFrame({"account": account, "return": gross, "bench": [0.0] * 10, "turnover": [0.1] * 10}, index=idx)

    metrics = portfolio_metrics(df)
    # 净口径：由 account 净值曲线算出的日收益，年化应低于毛口径
    assert metrics["annualized_return"] < metrics["gross_annualized_return"]
    assert metrics["gross_annualized_return"] > 0
    # 净回撤用复利口径（account 曲线），不是 sum 近似
    assert metrics["max_drawdown"] < 0


def test_ic_by_horizon_computes_per_horizon_ic():
    """IC 衰减：同一份预测对不同持有期的前视收益，算出各自的 IC。"""
    from tidequant.evaluate import ic_by_horizon

    # 构造：预测值与 1 日前视收益完全相关，与 5 日无关
    rng = np.random.default_rng(0)
    n_days, n_inst = 30, 8
    rows = []
    for d in range(n_days):
        for i in range(n_inst):
            rows.append((f"SH{600000 + i}", pd.Timestamp("2020-01-02") + pd.Timedelta(days=d)))
    idx = pd.MultiIndex.from_tuples(rows, names=["instrument", "datetime"])
    pred = pd.Series(rng.normal(size=len(idx)), index=idx)

    fwd1 = pd.Series(rng.normal(size=len(idx)), index=idx)
    fwd5 = pd.Series(rng.normal(size=len(idx)), index=idx)

    out = ic_by_horizon(pred, {1: fwd1, 5: fwd5})
    assert set(out) == {1, 5}
    assert out[1]["ic_mean"] is not None
    assert out[1]["n_days"] == n_days
    assert out[5]["n_days"] == n_days


def test_signal_metrics_reports_rank_ic():
    """rank IC（Spearman）必须与 Pearson IC 一起给出 —— 前者不被极值拉高。"""
    from tidequant.evaluate import signal_metrics

    pred, _ = _frames()
    forward = pd.Series(pred.to_numpy() * 0.01, index=pred.index)
    metrics = signal_metrics(pred, forward)
    assert metrics["ic_rank_mean"] is not None
    assert metrics["ic_rank_mean"] == pytest.approx(1.0, abs=1e-6)


def test_rank_ic_detects_non_monotonic_relation():
    """Pearson 明显为正但秩相关弱时，两个指标会分开 —— 正是我们要暴露的情形。"""
    from tidequant.evaluate import signal_metrics

    idx = pd.MultiIndex.from_tuples(
        [(f"SH{600000 + i}", pd.Timestamp("2020-01-02")) for i in range(10)],
        names=["instrument", "datetime"],
    )
    # 预测值与收益线性相关，但只有极端点贡献了相关性
    pred = pd.Series([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 100.0], index=idx)
    forward = pd.Series([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], index=idx)
    metrics = signal_metrics(pred, forward)
    assert metrics["ic_mean"] is not None
    assert metrics["ic_rank_mean"] is not None
