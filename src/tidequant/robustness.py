"""多窗口 + 多 seed 的样本外稳健性检验。

纪律：每个窗口内部仍是 train -> valid -> test 三段（valid 只用于 early stopping，
test 只用于评估）；各窗口的 test 段互不重叠；跨窗口不做任何参数选择。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from tidequant.config import ExperimentConfig, WalkForwardConfig


def _span(start: pd.Timestamp, years: int) -> list[str]:
    """从 start 起算 years 年的闭区间 [start, start+years-1day]。"""
    if years <= 0:
        return [start.strftime("%Y-%m-%d"), start.strftime("%Y-%m-%d")]
    end = start + pd.DateOffset(years=years) - pd.Timedelta(days=1)
    return [start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")]


def generate_windows(wf: WalkForwardConfig) -> list[dict]:
    """按 walk-forward 规则生成窗口。

    从 ``wf.start`` 开始，train -> valid -> test 依次占用指定年数，然后整体前进
    ``wf.step_years``；test 段超出 ``wf.end`` 时停止。
    """
    if wf.step_years <= 0:
        raise ValueError("walk_forward.step_years 必须为正数")
    cursor = pd.Timestamp(wf.start)
    end_limit = pd.Timestamp(wf.end) if wf.end else None
    windows: list[dict] = []
    while True:
        train = _span(cursor, wf.train_years)
        valid_start = pd.Timestamp(train[1]) + pd.Timedelta(days=1)
        valid = _span(valid_start, wf.valid_years)
        test_start = pd.Timestamp(valid[1]) + pd.Timedelta(days=1) if wf.valid_years > 0 else valid_start
        test = _span(test_start, wf.test_years)
        if end_limit is not None and pd.Timestamp(test[1]) > end_limit:
            break
        windows.append({"train": train, "valid": valid, "test": test})
        cursor = cursor + pd.DateOffset(years=wf.step_years)
    return windows


def resolve_windows(cfg: ExperimentConfig) -> list[dict]:
    """显式 ``windows`` 优先，否则按 ``walk_forward`` 规则生成。"""
    if cfg.robust.windows:
        windows = [dict(w) for w in cfg.robust.windows]
    elif cfg.robust.walk_forward is not None:
        windows = generate_windows(cfg.robust.walk_forward)
    else:
        raise ValueError("没有可用的检验窗口：请配置 robust.windows 或 robust.walk_forward")
    _assert_disjoint(windows)
    return windows


def _assert_disjoint(windows: list[dict]) -> None:
    """校验各窗口的 test 段互不重叠。"""
    spans = sorted((w["test"][0], w["test"][1]) for w in windows)
    for (_, earlier_end), (later_start, _) in zip(spans, spans[1:], strict=False):
        if later_start <= earlier_end:
            raise ValueError(f"各窗口的 test 段必须互不重叠，但 {later_start} 与 {earlier_end} 重叠")


def aggregate_metrics(rows: list[dict]) -> dict:
    """汇总一批运行结果的指标分布。

    每个指标给出 mean / std(ddof=1) / min / max / median；另给胜率：
    ``win_rate_annualized``（年化>0 的比例）与 ``win_rate_ir``（IR>0 的比例）。
    """
    if not rows:
        return {}

    values: dict[str, list[float]] = {}
    for row in rows:
        for section in ("portfolio", "signal"):
            for key, value in (row.get(section) or {}).items():
                if isinstance(value, (int, float)) and value == value:
                    values.setdefault(key, []).append(float(value))

    stats: dict = {}
    for key, series in values.items():
        array = pd.Series(series, dtype=float)
        stats[key] = {
            "mean": float(array.mean()),
            "std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
            "min": float(array.min()),
            "max": float(array.max()),
            "median": float(array.median()),
            "count": int(len(array)),
        }

    annual = values.get("annualized_return", [])
    ir = values.get("information_ratio", [])
    stats["win_rate_annualized"] = sum(1 for v in annual if v > 0) / len(annual) if annual else None
    stats["win_rate_ir"] = sum(1 for v in ir if v > 0) / len(ir) if ir else None
    return stats


@dataclass
class RobustResult:
    """一次稳健性检验的结果。"""

    robust_id: str
    rows: list[dict]
    summary: dict
    robust_dir: Path


def run_robustness(cfg: ExperimentConfig, root: Path | None = None) -> RobustResult:
    """按窗口 × seed 逐次训练评估，产出样本外稳健性统计。"""
    from datetime import datetime

    from tidequant.pipeline import train_and_evaluate
    from tidequant.runs import run_root

    windows = resolve_windows(cfg)
    seeds = list(cfg.robust.seeds) or [cfg.experiment.seed]

    robust_id = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{cfg.experiment.name}-robust"
    base = run_root(root)
    robust_dir = base / "robust" / robust_id
    robust_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for index, window in enumerate(windows):
        for seed in seeds:
            variant = cfg.model_copy(deep=True)
            variant.segments.train = list(window["train"])
            variant.segments.valid = list(window["valid"])
            variant.segments.test = list(window["test"])
            variant.experiment.seed = seed
            metrics = train_and_evaluate(variant)
            rows.append(
                {
                    "window_index": index,
                    "train": list(window["train"]),
                    "valid": list(window["valid"]),
                    "test": list(window["test"]),
                    "seed": seed,
                    "portfolio": metrics["portfolio"],
                    "signal": metrics["signal"],
                }
            )

    stats = aggregate_metrics(rows)
    summary = {
        "robust_id": robust_id,
        "experiment": cfg.experiment.name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "seeds": seeds,
        "windows": [
            {"index": i, "train": w["train"], "valid": w["valid"], "test": w["test"]} for i, w in enumerate(windows)
        ],
        "trainings": len(windows) * len(seeds),
        "rows": rows,
        "stats": stats,
        "win_rate_annualized": stats.get("win_rate_annualized"),
        "win_rate_ir": stats.get("win_rate_ir"),
    }

    (robust_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    _write_results_csv(robust_dir / "results.csv", rows)

    from tidequant.html_report import write_robust_report

    write_robust_report(robust_dir, summary)
    return RobustResult(robust_id=robust_id, rows=rows, summary=summary, robust_dir=robust_dir)


def _write_results_csv(path: Path, rows: list[dict]) -> None:
    import csv

    metric_keys: list[str] = []
    for row in rows:
        for key in list(row.get("portfolio") or {}) + list(row.get("signal") or {}):
            if key not in metric_keys:
                metric_keys.append(key)

    header = [
        "window_index",
        "train_start",
        "train_end",
        "valid_start",
        "valid_end",
        "test_start",
        "test_end",
        "seed",
        *metric_keys,
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in rows:
            portfolio = row.get("portfolio") or {}
            signal = row.get("signal") or {}
            writer.writerow(
                [
                    row.get("window_index", ""),
                    *(row.get("train") or ["", ""]),
                    *(row.get("valid") or ["", ""]),
                    *(row.get("test") or ["", ""]),
                    row.get("seed", ""),
                    *[portfolio.get(key, signal.get(key, "")) for key in metric_keys],
                ]
            )
