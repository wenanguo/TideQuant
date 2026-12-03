"""策略参数敏感性扫描：训练一次，扫描多组组合参数。

纪律：默认只在 ``segments.valid`` 上扫描 —— 用 test 段选参数等于把 test 变成
调参集，报告出来的样本外收益将失去意义。``include_test=True`` 时才会额外扫描
test 段，且产物与页面上都会明确标注。
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from tidequant.config import ExperimentConfig, apply_overrides

MAX_COMBINATIONS = 64


def expand_grid(params: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """把 ``{参数路径: 候选值列表}`` 展开成笛卡尔积。"""
    if not params:
        raise ValueError("sweep.params 为空：没有可扫描的参数")
    keys = list(params)
    values = []
    for key in keys:
        candidates = params[key]
        if not isinstance(candidates, list) or not candidates:
            raise ValueError(f"扫描参数 {key!r} 的候选值必须是非空列表")
        values.append(candidates)

    total = 1
    for candidates in values:
        total *= len(candidates)
    if total > MAX_COMBINATIONS:
        raise ValueError(f"扫描组合数 {total} 超过上限 {MAX_COMBINATIONS}，请收窄网格")

    return [dict(zip(keys, combo)) for combo in itertools.product(*values)]


def sort_results(results: list[dict], select_by: str) -> list[dict]:
    """按指标排序：回撤取绝对值最小，其余降序；缺失指标排最后。"""
    if select_by == "max_drawdown":
        return sorted(
            results,
            key=lambda row: (
                _metric(row, select_by) is None,
                abs(_metric(row, select_by)) if _metric(row, select_by) is not None else 0.0,
            ),
        )
    return sorted(
        results,
        key=lambda row: (
            _metric(row, select_by) is None,
            -(_metric(row, select_by) or 0.0) if _metric(row, select_by) is not None else 0.0,
        ),
    )


def _metric(row: dict, select_by: str) -> float | None:
    value = (row.get("portfolio") or {}).get(select_by)
    if isinstance(value, (int, float)) and value == value:
        return float(value)
    return None


@dataclass
class SweepResult:
    """一次扫描的结果。"""

    sweep_id: str
    results: list[dict] = field(default_factory=list)
    best: dict | None = None
    sweep_dir: Path | None = None
    summary: dict = field(default_factory=dict)


def _override_strings(combo: dict[str, Any]) -> list[str]:
    return [f"{key}={value}" for key, value in combo.items()]


def run_sweep(
    cfg: ExperimentConfig,
    root: Path | None = None,
    include_test: bool = False,
) -> SweepResult:
    """在 valid 段扫描策略参数（模型只训练一次，全部组合共用）。"""
    from tidequant.backtest import run_backtest
    from tidequant.dataset import build_dataset, build_handler, fetch_label
    from tidequant.evaluate import portfolio_metrics, signal_metrics
    from tidequant.model import build_model
    from tidequant.runtime import ensure_dirs, experiment_recorder, init_qlib, resolve_provider_uri, sqlite_uri
    from tidequant.runs import run_root

    grid = expand_grid(cfg.sweep.params)
    segments = [cfg.sweep.segment]
    if include_test and cfg.sweep.segment != "test":
        segments.append("test")

    provider_uri = resolve_provider_uri(cfg.data)
    base = run_root(root)
    dirs = ensure_dirs(base.parent)
    init_qlib(provider_uri, dirs["cache"], cfg.data.region)

    sweep_id = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{cfg.experiment.name}-sweep"
    sweep_dir = base / "sweeps" / sweep_id
    sweep_dir.mkdir(parents=True, exist_ok=True)

    mlflow_uri = sqlite_uri(dirs["tidequant"] / "mlflow.db")
    results: list[dict] = []
    curves: dict[str, dict] = {}

    with experiment_recorder(f"{cfg.experiment.name}-sweep", mlflow_uri):
        handler = build_handler(cfg)
        dataset = build_dataset(cfg, handler)
        model = build_model(cfg)
        model.fit(dataset)

        for segment in segments:
            pred = model.predict(dataset, segment=segment)
            label = fetch_label(cfg, segment)
            for index, combo in enumerate(grid):
                variant = apply_overrides(cfg, _override_strings(combo))
                result = run_backtest(variant, pred, segment=segment)
                portfolio = portfolio_metrics(result.report_normal)
                signal = signal_metrics(pred, label)
                entry = {
                    "params": combo,
                    "segment": segment,
                    "portfolio": portfolio,
                    "signal": signal,
                    "equity_curve": _equity_curve(result.report_normal),
                }
                results.append(entry)
                key = f"{segment}#" + ",".join(f"{k}={v}" for k, v in combo.items())
                curves[key] = entry["equity_curve"]

    ordered = sort_results(results, cfg.sweep.select_by)
    best = ordered[0] if ordered else None
    summary = {
        "sweep_id": sweep_id,
        "experiment": cfg.experiment.name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "segment": cfg.sweep.segment,
        "include_test": include_test,
        "select_by": cfg.sweep.select_by,
        "grid": cfg.sweep.params,
        "model_note": "模型只训练一次，全部参数组合共用同一份模型与预测值",
        "results": ordered,
        "best": best,
    }

    (sweep_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    _write_results_csv(sweep_dir / "results.csv", ordered)

    from tidequant.html_report import write_sweep_report

    write_sweep_report(sweep_dir, summary, curves)
    return SweepResult(sweep_id=sweep_id, results=ordered, best=best, sweep_dir=sweep_dir, summary=summary)


def _equity_curve(report_normal) -> dict[str, list]:
    """把组合日报压成可序列化的净值曲线。"""
    from tidequant.report import equity_frame

    frame = equity_frame(report_normal)
    payload: dict[str, list] = {"datetime": [str(idx.date()) for idx in frame.index]}
    for column in frame.columns:
        payload[column] = [None if value != value else float(value) for value in frame[column]]
    return payload


def _write_results_csv(path: Path, results: list[dict]) -> None:
    import csv

    param_keys: list[str] = []
    for row in results:
        for key in row.get("params", {}):
            if key not in param_keys:
                param_keys.append(key)
    metric_keys: list[str] = []
    for row in results:
        for key in row.get("portfolio", {}):
            if key not in metric_keys:
                metric_keys.append(key)
    signal_keys: list[str] = []
    for row in results:
        for key in row.get("signal", {}):
            if key not in signal_keys:
                signal_keys.append(key)

    header = ["segment", *param_keys, *metric_keys, *signal_keys]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in results:
            portfolio = row.get("portfolio") or {}
            signal = row.get("signal") or {}
            writer.writerow(
                [
                    row.get("segment", ""),
                    *[row.get("params", {}).get(key, "") for key in param_keys],
                    *[portfolio.get(key, "") for key in metric_keys],
                    *[signal.get(key, "") for key in signal_keys],
                ]
            )
