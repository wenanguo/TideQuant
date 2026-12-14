"""信号分层分析（quantile / layered backtest）。

把每天的股票按预测值从低到高分成 N 组，看各组的平均前视收益是否**单调**：

- 单调 → 信号是一个真实的多空排序信号，可以据此构建组合；
- 不单调 → 信号的预测力集中在个别标的或个别时段，不可靠。

这是因子研究里的标准体检手段，比「看 IC 曲线」更直观：IC 是平均意义上的，
分层能暴露「只有最极端的一组有效」或者「中间几组反向」的情况。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def normalize_index(series: pd.Series) -> pd.Series:
    """把索引统一成 (instrument, datetime)。

    qlib 内部的 ``model.predict`` 返回 **(datetime, instrument)**，
    而 ``D.features`` 返回 **(instrument, datetime)** —— 两者直接对齐会得到空集。
    """
    if isinstance(series.index, pd.MultiIndex) and list(series.index.names) == ["datetime", "instrument"]:
        series = series.copy()
        series.index = series.index.swaplevel(0, 1)
        series.index.names = ["instrument", "datetime"]
    return series


def assign_quantiles(pred: pd.Series, n_quantiles: int = 5) -> pd.Series:
    """逐日按预测值分组，返回组标签（Q1 最低 → Qn 最高）。

    用向量化实现（组内排名 → 按名次切分），避免 groupby.apply 的索引/排序坑。
    """
    if n_quantiles < 2:
        raise ValueError(f"分组数必须 >= 2，收到 {n_quantiles}")
    if pred.index.nlevels != 2:
        raise ValueError("预测值必须是 (instrument, datetime) 两级索引")

    by_day = pred.groupby(level="datetime")
    ranks = by_day.rank(method="first")
    counts = by_day.transform("size").astype(float)
    scaled = ranks / counts * n_quantiles
    groups = scaled.apply(lambda value: min(n_quantiles, int(value) + 1)).astype(int)
    groups.name = "group"
    return groups


def layered_returns(pred: pd.Series, forward: pd.Series, n_quantiles: int = 5) -> pd.DataFrame:
    """逐日各分组的平均前视收益。

    返回按日期索引、列为 ``Q1..Qn`` 的 DataFrame。
    """
    labels = assign_quantiles(pred, n_quantiles)
    pred = normalize_index(pred)
    forward = normalize_index(forward)
    labels = normalize_index(labels)
    joined = pd.DataFrame({"pred": pred, "forward": forward, "group": labels}).dropna()
    if joined.empty:
        return pd.DataFrame(columns=[f"Q{i}" for i in range(1, n_quantiles + 1)])
    joined["group"] = joined["group"].astype(int)
    grouped = joined.groupby(["datetime", "group"])["forward"].mean().unstack("group")
    grouped = grouped.reindex(columns=range(1, n_quantiles + 1))
    grouped.columns = [f"Q{i}" for i in range(1, n_quantiles + 1)]
    return grouped.sort_index()


def _cross_section_zscore(values: np.ndarray) -> np.ndarray:
    """横截面标准化（去均值、除标准差）；标准差为 0 时返回全 0。"""
    centered = values - values.mean()
    std = centered.std()
    if std == 0 or not np.isfinite(std):
        return np.zeros_like(centered)
    return centered / std


def _corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return float("nan")
    x_c, y_c = x - x.mean(), y - y.mean()
    denom = np.sqrt((x_c**2).sum() * (y_c**2).sum())
    if denom == 0 or not np.isfinite(denom):
        return float("nan")
    return float((x_c * y_c).sum() / denom)


def _aligned_frame(signal: pd.Series, forward: pd.Series, styles: dict[str, pd.Series]) -> pd.DataFrame:
    """把信号、前视收益与风格代理按索引对齐成一张表。

    必须先对齐：qlib 的 model.predict 与 D.features 返回的行序/行数都可能不同，
    直接按位置取行会静默算错。
    """
    signal_n = normalize_index(signal)
    forward_n = normalize_index(forward)
    columns = [signal_n.rename("signal"), forward_n.rename("forward")]
    columns += [normalize_index(series).rename(name) for name, series in styles.items()]
    frame = pd.concat(columns, axis=1, join="inner").dropna()
    return frame.sort_index()


def neutralize_signal(signal: pd.Series, styles: dict[str, pd.Series]) -> pd.Series:
    """逐日把信号对风格代理做横截面回归，取残差（即“中性化后的 alpha”）。

    风格代理与信号都做横截面 z-score；回归用最小二乘（不引入额外依赖）。
    """
    if not styles:
        raise ValueError("至少需要一个风格代理")
    frame = _aligned_frame(signal, signal, styles)
    residual = pd.Series(index=frame.index, dtype=float)

    for _date, group in frame.groupby(level="datetime"):
        yz = _cross_section_zscore(group["signal"].to_numpy(dtype=float))
        x = np.column_stack([_cross_section_zscore(group[name].to_numpy(dtype=float)) for name in styles])
        beta, *_ = np.linalg.lstsq(x, yz, rcond=None)
        residual.loc[group.index] = yz - x @ beta
    return residual


def style_analysis(
    signal: pd.Series,
    forward: pd.Series,
    styles: dict[str, pd.Series],
) -> dict[str, Any]:
    """中性化检验：信号的预测力有多少来自风格暴露。

    - ``ic_raw``：信号与前视收益的原始 IC
    - ``ic_neutral``：信号对风格回归后的残差与前视收益的 IC
    - ``ic_retention``：中性化后保留的预测力比例（1 = 完全独立于风格）
    - ``style_ics``：每个风格代理自身的 IC
    - ``signal_style_r2_mean``：信号被风格代理解释的平均比例
    - ``style_r2_mean``：风格代理对前视收益横截面方差的平均解释度
    """
    if not styles:
        raise ValueError("至少需要一个风格代理")
    frame = _aligned_frame(signal, forward, styles)
    style_names = list(styles)

    ic_raw_list: list[float] = []
    ic_neutral_list: list[float] = []
    style_ic_list: dict[str, list[float]] = {name: [] for name in style_names}
    r2_list: list[float] = []
    signal_r2_list: list[float] = []

    for _date, group in frame.groupby(level="datetime"):
        if len(group) < 10:
            continue
        yz = _cross_section_zscore(group["forward"].to_numpy(dtype=float))
        sz = _cross_section_zscore(group["signal"].to_numpy(dtype=float))
        x = np.column_stack([_cross_section_zscore(group[name].to_numpy(dtype=float)) for name in style_names])

        beta, *_ = np.linalg.lstsq(x, yz, rcond=None)
        resid = yz - x @ beta
        ss_total = float((yz**2).sum())
        r2_list.append(1 - float((resid**2).sum()) / ss_total if ss_total > 0 else 0.0)

        ic_raw_list.append(_corr(sz, yz))

        # 中性化后的信号：信号对风格回归后的残差
        beta_s, *_ = np.linalg.lstsq(x, sz, rcond=None)
        s_resid = sz - x @ beta_s
        ss_signal = float((sz**2).sum())
        signal_r2_list.append(1 - float((s_resid**2).sum()) / ss_signal if ss_signal > 0 else 0.0)
        # 残差退化时（信号完全被风格解释），相关性只是数值噪声 —— 直接记 0
        if np.std(s_resid) < 1e-8 * max(np.std(sz), 1e-12):
            ic_neutral_list.append(0.0)
        else:
            ic_neutral_list.append(_corr(s_resid, yz))

        for index, name in enumerate(style_names):
            style_ic_list[name].append(_corr(x[:, index], yz))

    def _mean(values: list[float]) -> float | None:
        arr = np.array([v for v in values if np.isfinite(v)], dtype=float)
        return float(arr.mean()) if len(arr) else None

    ic_raw = _mean(ic_raw_list)
    ic_neutral = _mean(ic_neutral_list)
    retention = None
    if ic_raw is not None and ic_neutral is not None and abs(ic_raw) > 1e-12:
        retention = abs(ic_neutral) / abs(ic_raw)
    return {
        "ic_raw": ic_raw,
        "ic_neutral": ic_neutral,
        "ic_retention": retention,
        "style_ics": {name: _mean(values) for name, values in style_ic_list.items()},
        "style_r2_mean": _mean(r2_list),
        "signal_style_r2_mean": _mean(signal_r2_list),
        "n_days": len(ic_raw_list),
    }


def turnover_attribution(report_normal: pd.DataFrame, periods: int = 238) -> dict[str, Any]:
    """换手归因：把收益拆成「市场暴露 / 选股 alpha / 交易成本」三块。

    年化按 ``periods`` 个交易日折算，默认 **238** —— 与 qlib ``risk_analysis`` 的
    日频因子一致（用 252 会让归因与 ``summary.json`` 里的指标对不上）。

    - **市场暴露**：对基准做回归得到的 beta × 基准年均收益
    - **选股 alpha**：扣除 beta 之后的残差年均（与市场无关的部分）
    - **交易成本**：毛收益与净收益之差（qlib 的 ``return`` 列是成本前口径，
      账户净值 ``account`` 是含成本的真值）

    另外给出「额外成本余量」：在当前成本假设**之上**，还能承受多少额外的
    单边买入+卖出合计成本，净 alpha（相对基准）才会归零 —— 它直接告诉你
    这个策略还有多少成本缓冲。
    """
    if report_normal is None or report_normal.empty:
        return {}

    account = report_normal["account"].astype(float)
    net_returns = account.pct_change().dropna()
    gross_returns = report_normal["return"].astype(float).reindex(net_returns.index)
    gross_returns = gross_returns.dropna()
    net_returns = net_returns.reindex(gross_returns.index).dropna()

    gross_annualized = float(gross_returns.mean() * periods)
    net_annualized = float(net_returns.mean() * periods)
    cost_drag = gross_annualized - net_annualized

    avg_turnover = None
    if "turnover" in report_normal.columns:
        avg_turnover = float(report_normal["turnover"].astype(float).mean())

    market_contribution = None
    selection_contribution = None
    beta = None
    alpha_daily = None
    if "bench" in report_normal.columns:
        bench = report_normal["bench"].astype(float).reindex(net_returns.index).dropna()
        joined = pd.DataFrame({"net": net_returns, "bench": bench}).dropna()
        if len(joined) > 30:
            x = joined["bench"].to_numpy(dtype=float)
            y = joined["net"].to_numpy(dtype=float)
            beta, alpha_daily = _ols_slope_intercept(x, y)
            market_contribution = float(beta * x.mean() * periods)
            selection_contribution = float(alpha_daily * periods)

    breakeven = None
    if selection_contribution is not None and avg_turnover:
        per_year_turnover = avg_turnover * periods
        if per_year_turnover > 0:
            breakeven = float(selection_contribution / per_year_turnover)

    cost_share = float(cost_drag / gross_annualized) if gross_annualized else None

    return {
        "gross_annualized": gross_annualized,
        "net_annualized": net_annualized,
        "cost_drag_annualized": float(cost_drag),
        "market_contribution_annualized": market_contribution,
        "selection_contribution_annualized": selection_contribution,
        "beta": beta,
        "alpha_daily": alpha_daily,
        "avg_daily_turnover": avg_turnover,
        "cost_share_of_gross": cost_share,
        "extra_cost_headroom": breakeven,
        "n_days": int(len(net_returns)),
    }


def _ols_slope_intercept(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """最小二乘斜率与截距（不引入额外依赖）。"""
    x_mean, y_mean = x.mean(), y.mean()
    denom = float(((x - x_mean) ** 2).sum())
    if denom == 0:
        return 0.0, float(y_mean)
    slope = float(((x - x_mean) * (y - y_mean)).sum() / denom)
    intercept = float(y_mean - slope * x_mean)
    return slope, intercept


def quantile_group_stats(layers: pd.DataFrame) -> dict[str, Any]:
    """分层统计：各组均值、多空价差、单调性与胜率。"""
    if layers.empty:
        return {
            "group_means": {},
            "spread_mean": None,
            "spread_std": None,
            "spread_ir": None,
            "monotonicity": None,
            "top_bottom_win_rate": None,
            "n_days": 0,
        }

    group_means = {col: float(layers[col].mean()) for col in layers.columns}
    spread = layers[layers.columns[-1]] - layers[layers.columns[0]]
    spread = spread.dropna()
    spread_mean = float(spread.mean()) if len(spread) else None
    spread_std = float(spread.std(ddof=1)) if len(spread) > 1 else 0.0
    spread_ir = (spread_mean / spread_std * np.sqrt(238)) if (spread_mean is not None and spread_std) else None

    # 单调性：逐日检查各组收益是否随组号递增，统计满足的比例
    diffs = layers.diff(axis=1).iloc[:, 1:]
    if diffs.empty:
        monotonicity = None
    else:
        per_day = (diffs > 0).all(axis=1)
        monotonicity = float(per_day.mean())

    return {
        "group_means": group_means,
        "spread_mean": spread_mean,
        "spread_std": spread_std,
        "spread_ir": spread_ir,
        "monotonicity": monotonicity,
        "top_bottom_win_rate": float((spread > 0).mean()) if len(spread) else None,
        "n_days": int(len(layers)),
    }


def cost_sensitivity(
    report_normal: pd.DataFrame,
    multipliers: list[float] | None = None,
    periods: int = 238,
) -> dict[str, Any]:
    """成本假设敏感性：**不重训**，用已有日报重算不同成本水平下的结果。

    做法：把当日的「毛收益」与「交易成本」拆开，再按新的费率重算净值曲线。

    - 当日换手额 = ``total_turnover`` 的日增量
    - 当日成本率 = ``total_cost`` 的日增量 ÷ 当日换手额（即当前假设的综合费率）
    - 毛日收益 = 净值日收益 + 当日成本 ÷ 前一日资产
    - 新净日收益 = 毛日收益 − 当日换手额 ÷ 前一日资产 × 当前费率 × 倍数

    参数
    ----
    report_normal : DataFrame
        qlib 组合日报（需含 ``account``、``total_turnover``、``total_cost``）。
    multipliers : list[float]
        成本假设的倍数。``0`` = 零成本，``1`` = 当前假设，``2`` = 双倍成本。
    periods : int
        年化因子，默认 238（与 qlib ``risk_analysis`` 一致）。

    返回
    ----
    dict
        ``base_cost_rate``（当前综合费率）、``rows``（每个倍数的指标）。
    """
    if report_normal is None or report_normal.empty:
        return {}
    multipliers = multipliers if multipliers is not None else [0.0, 0.5, 1.0, 2.0, 3.0]

    frame = report_normal.copy()
    account = frame["account"].astype(float)
    prev_account = account.shift(1)
    turnover_amt = frame["total_turnover"].astype(float).diff()
    cost_amt = frame["total_cost"].astype(float).diff()

    valid = (prev_account > 0) & turnover_amt.notna() & (turnover_amt > 0)
    if not valid.any():
        return {}
    implied_rate = float((cost_amt[valid].sum()) / turnover_amt[valid].sum())
    # 逐日实际费率（某日成本为 0 时回退到全局费率，避免除零噪声）
    daily_rate = (cost_amt / turnover_amt).where(valid, implied_rate).fillna(implied_rate)

    net_returns = account.pct_change()
    # 毛日收益 = 净日收益 + 当日成本占前一日资产的比例
    gross_returns = net_returns + cost_amt / prev_account
    turnover_ratio = turnover_amt / prev_account

    bench = None
    if "bench" in frame.columns:
        # qlib 报告里的 ``bench`` 就是**日收益**序列（不是累计）
        bench = frame["bench"].astype(float)

    rows = []
    for multiplier in multipliers:
        new_net = gross_returns - turnover_ratio * daily_rate * multiplier
        new_net = new_net.dropna()
        years = len(new_net) / periods
        # ⚠ 年化用**算术**口径（mean × 238），与 qlib risk_analysis / 本项目其他指标一致；
        #   几何口径在高波动下会低 σ²/2（这里约 4 个百分点），会和别处对不上。
        annualized = float(new_net.mean() * periods)
        row: dict[str, Any] = {
            "multiplier": float(multiplier),
            "annualized_return": annualized,
            "volatility": float(new_net.std() * (periods**0.5)),
        }
        if bench is not None:
            bench_ret = bench.reindex(new_net.index).dropna()
            aligned = new_net.reindex(bench_ret.index).dropna()
            bench_aligned = bench_ret.reindex(aligned.index)
            if len(aligned) > 20:
                excess = aligned - bench_aligned
                row["information_ratio"] = float(excess.mean() / excess.std() * (periods**0.5))
                row["excess_annualized"] = float(excess.mean() * periods)
        rows.append(row)
    return {"base_cost_rate": implied_rate, "n_days": int(len(new_net)), "rows": rows}
