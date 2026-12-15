"""流水线编排：数据 → 训练 → 预测 → 评估 → 回测 → 归档。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tidequant.analysis import (
    cost_sensitivity,
    layered_returns,
    quantile_group_stats,
    style_analysis,
    turnover_attribution,
)
from tidequant.backtest import run_backtest
from tidequant.config import ExperimentConfig
from tidequant.dataset import (
    build_dataset,
    build_handler,
    fetch_forward_returns,
    fetch_label,
    fetch_style_factors,
)
from tidequant.evaluate import ic_by_horizon, ic_series, portfolio_metrics, signal_metrics
from tidequant.model import build_model
from tidequant.report import build_summary, write_run_artifacts
from tidequant.runs import append_index, new_run_id, run_dir, run_root
from tidequant.runtime import ensure_dirs, experiment_recorder, init_qlib, resolve_provider_uri, sqlite_uri

STAGES = ["init", "dataset", "train", "predict", "evaluate", "backtest", "report"]

# IC 衰减分析的持有期（交易日）
IC_DECAY_HORIZONS = [1, 3, 5, 10, 20]


@dataclass
class RunResult:
    """一次运行的结果。"""

    run_id: str
    run_dir: Path
    summary: dict[str, Any]


def implied_holding_days(cfg: ExperimentConfig) -> float | None:
    """配置隐含的平均持有期（交易日）= topk / n_drop。

    每天换掉 n_drop 只、共持有 topk 只 → 组合的平均持有期约 topk/n_drop 天。
    把它和 IC 衰减曲线放在一起看，就能判断「换手节奏是否匹配信号的有效期」。
    """
    topk = cfg.strategy.kwargs.get("topk")
    n_drop = cfg.strategy.kwargs.get("n_drop")
    if isinstance(topk, (int, float)) and isinstance(n_drop, (int, float)) and n_drop:
        return float(topk) / float(n_drop)
    return None


def _prepare_runtime(cfg: ExperimentConfig, root: Path | None = None) -> tuple[Path, dict[str, Path]]:
    """校验数据位置并初始化 qlib 运行环境。"""
    provider_uri = resolve_provider_uri(cfg.data)
    dirs = ensure_dirs(run_root(root).parent)
    # ⚠ 缓存目录必须来自配置（``data.cache_dir``）—— 多个实验并行跑时共用同一个
    #   qlib 缓存目录会互相覆盖（qlib 写缓存不是并发安全的）。
    cache_dir = Path(cfg.data.cache_dir).expanduser()
    if not cache_dir.is_absolute():
        cache_dir = dirs["root"] / cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    init_qlib(provider_uri, cache_dir, cfg.data.region, cfg.data.kernels)
    dirs["cache"] = cache_dir
    return provider_uri, dirs


def run_pipeline_dry(cfg: ExperimentConfig, root: Path | None = None) -> dict[str, Any]:
    """只做配置与数据校验，返回将要执行的阶段计划。

    为了让计划里的回测区间与真实执行一致，这里会初始化 qlib 并读取交易日历
    （不计算任何特征、不训练）。
    """
    from tidequant.backtest import backtest_time_range

    _prepare_runtime(cfg, root)
    return {
        "stages": list(STAGES),
        "train": (cfg.segments.train[0], cfg.segments.train[1]),
        "valid": (cfg.segments.valid[0], cfg.segments.valid[1]),
        "test": (cfg.segments.test[0], cfg.segments.test[1]),
        "backtest": backtest_time_range(cfg),
        "universe": cfg.data.universe,
        "experiment": cfg.experiment.name,
    }


def train_and_evaluate(cfg: ExperimentConfig) -> dict[str, Any]:
    """训练一次并在 ``segments.test`` 上评估，返回组合与信号指标。

    与 :func:`run_experiment` 的区别：不落盘任何产物，只返回指标 —— 供
    稳健性检验批量调用（每次窗口/种子都要重新训练）。
    """
    from tidequant.backtest import run_backtest
    from tidequant.dataset import build_dataset, build_handler, fetch_forward_returns, fetch_label
    from tidequant.evaluate import ic_by_horizon, portfolio_metrics, signal_metrics
    from tidequant.model import build_model

    _prepare_runtime(cfg, None)
    with experiment_recorder(cfg.experiment.name, sqlite_uri(Path.cwd() / ".tidequant" / "mlflow.db")):
        handler = build_handler(cfg)
        dataset = build_dataset(cfg, handler)
        model = build_model(cfg)
        model.fit(dataset)
        pred = model.predict(dataset, segment="test")
        label = fetch_label(cfg, "test")
        result = run_backtest(cfg, pred, segment="test")
        portfolio = portfolio_metrics(result.report_normal)
        signal = signal_metrics(pred, label)
        forward = fetch_forward_returns(cfg, IC_DECAY_HORIZONS, "test")
        decay = ic_by_horizon(pred, forward)
        layers = quantile_group_stats(layered_returns(pred, label, n_quantiles=5))
    return {"portfolio": portfolio, "signal": signal, "ic_decay": decay, "layers": layers}


def run_experiment(cfg: ExperimentConfig, root: Path | None = None) -> RunResult:
    """跑完整流水线并把产物落到 ``runs/<run_id>/``。"""
    _provider_uri, dirs = _prepare_runtime(cfg, root)

    run_id = new_run_id(cfg.experiment.name, cfg.experiment.tag)
    target_dir = run_dir(run_id, root)
    mlflow_uri = sqlite_uri(dirs["tidequant"] / "mlflow.db")

    with experiment_recorder(cfg.experiment.name, mlflow_uri):
        handler = build_handler(cfg)
        dataset = build_dataset(cfg, handler)
        model = build_model(cfg)
        model.fit(dataset)
        pred = model.predict(dataset, segment="test")
        label = fetch_label(cfg)
        signal = signal_metrics(pred, label)
        ic = ic_series(pred, label)

        backtest_result = run_backtest(cfg, pred)
        portfolio = portfolio_metrics(backtest_result.report_normal)
        forward = fetch_forward_returns(cfg, IC_DECAY_HORIZONS, "test")
        decay = ic_by_horizon(pred, forward)
        layers = layered_returns(pred, forward[1], n_quantiles=5)
        layer_stats = quantile_group_stats(layers)
        style_factors = fetch_style_factors(cfg, segment="test")
        style_stats = style_analysis(pred, forward[1], style_factors)
        attribution = turnover_attribution(backtest_result.report_normal)
        # ⚠ 成本敏感度**每次运行都算** —— 结论对成本假设的依赖必须和结论一起出现，
        #   否则「年化 38%」会被当成承诺（0×/1×/2×/3× 一览）。
        cost_curve = cost_sensitivity(backtest_result.report_normal)

    summary = build_summary(
        cfg,
        run_id,
        portfolio,
        signal,
        extra={
            "ic_decay": decay,
            "implied_holding_days": implied_holding_days(cfg),
            "layers": layer_stats,
            "style": style_stats,
            "attribution": attribution,
            "cost_sensitivity": cost_curve,
        },
    )
    write_run_artifacts(
        target_dir,
        summary,
        cfg,
        backtest_result.report_normal,
        backtest_result.positions,
        ic,
        predictions=pred,
    )
    append_index(summary, root)
    from tidequant.html_report import write_index

    write_index(root)
    return RunResult(run_id=run_id, run_dir=target_dir, summary=summary)
