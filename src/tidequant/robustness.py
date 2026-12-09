"""多窗口 + 多 seed 的样本外稳健性检验。

纪律：每个窗口内部仍是 train -> valid -> test 三段（valid 只用于 early stopping，
test 只用于评估）；各窗口的 test 段互不重叠；跨窗口不做任何参数选择。
"""

from __future__ import annotations

import json
import sys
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
    # 带上原始编号，便于「只跑指定窗口」时仍显示正确的窗口号
    for index, window in enumerate(windows):
        window.setdefault("index", index)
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


def seed_variation(rows: list[dict], metric: str = "annualized_return") -> dict:
    """区分「窗口造成的波动」与「换种子造成的波动」。

    对每个窗口，算该窗口内多个 seed 的标准差（种子效应），再取这些标准差的
    平均；窗口之间的标准差则是窗口效应。两者相比可看出哪个维度更主导。
    """
    per_window: dict[int, list[float]] = {}
    for row in rows:
        value = (row.get("portfolio") or {}).get(metric, (row.get("signal") or {}).get(metric))
        if isinstance(value, (int, float)) and value == value:
            per_window.setdefault(row.get("window_index", 0), []).append(float(value))

    if not per_window:
        return {"metric": metric, "seed_std_mean": None, "window_std": None, "windows": 0}

    within = [(pd.Series(values).std(ddof=1) if len(values) > 1 else 0.0) for values in per_window.values()]
    means = pd.Series([pd.Series(values).mean() for values in per_window.values()], dtype=float)
    return {
        "metric": metric,
        "seed_std_mean": float(sum(within) / len(within)),
        "window_std": float(means.std(ddof=1)) if len(means) > 1 else 0.0,
        "windows": len(per_window),
        "seeds_per_window": max(len(v) for v in per_window.values()),
    }


@dataclass
class RobustResult:
    """一次稳健性检验的结果。"""

    robust_id: str
    rows: list[dict]
    summary: dict
    robust_dir: Path


def _evaluate_window_in_subprocess(
    cfg: ExperimentConfig,
    config_path: Path,
    seeds: list[int],
    overrides: list[str] | None = None,
) -> list[dict]:
    """在独立子进程里评估一个窗口的多个 seed，避免长循环把内存压垮。

    同一窗口内多个 seed 共用同一份特征与数据集（特征计算是最贵的一步），
    窗口跑完整个子进程退出，内存立刻归还系统。
    """
    import subprocess

    cmd = [
        sys.executable,
        "-m",
        "tidequant._worker",
        "--config",
        str(config_path),
        "--train",
        *cfg.segments.train,
        "--valid",
        *cfg.segments.valid,
        "--test",
        *cfg.segments.test,
        "--seeds",
        ",".join(str(seed) for seed in seeds),
    ]
    for override in overrides or []:
        cmd += ["--override", override]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    marker = "__TQ_RESULT__"
    for line in (proc.stdout or "").splitlines():
        if line.startswith(marker):
            return json.loads(line[len(marker) :])
    tail = (proc.stderr or proc.stdout or "")[-800:]
    raise RuntimeError(f"子进程评估失败 (exit={proc.returncode}): {tail}")


def run_robustness(
    cfg: ExperimentConfig,
    root: Path | None = None,
    config_path: Path | None = None,
    overrides: list[str] | None = None,
) -> RobustResult:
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
        variant = cfg.model_copy(deep=True)
        variant.segments.train = list(window["train"])
        variant.segments.valid = list(window["valid"])
        variant.segments.test = list(window["test"])

        if config_path is not None:
            window_metrics = _evaluate_window_in_subprocess(variant, config_path, seeds, overrides)
        else:
            window_metrics = []
            for seed in seeds:
                single = variant.model_copy(deep=True)
                single.experiment.seed = seed
                metrics = train_and_evaluate(single)
                window_metrics.append({"seed": seed, **metrics})

        done = len(rows) + len(window_metrics)
        print(
            f"[robust] 窗口 W{index} 完成（{done}/{len(windows) * len(seeds)} 次训练，"
            f"用时 {__import__('time').strftime('%H:%M:%S', __import__('time').gmtime())}）",
            flush=True,
        )
        for metrics in window_metrics:
            rows.append(
                {
                    "window_index": int(window.get("index", index)),
                    "train": list(window["train"]),
                    "valid": list(window["valid"]),
                    "test": list(window["test"]),
                    "seed": metrics.get("seed"),
                    "portfolio": metrics.get("portfolio", {}),
                    "signal": metrics.get("signal", {}),
                    "layers": metrics.get("layers", {}),
                }
            )

    stats = aggregate_metrics(rows)
    variation = {
        "annualized_return": seed_variation(rows, "annualized_return"),
        "information_ratio": seed_variation(rows, "information_ratio"),
    }
    summary = {
        "robust_id": robust_id,
        "experiment": cfg.experiment.name,
        # ⚠ 必须记下**数据集标识** —— 否则不同数据集上的运行无法区分，
        #   事后对比只能靠猜（历史上就因此把旧实验误归类过）。
        "provider_uri": str(cfg.data.provider_uri or ""),
        "universe": cfg.data.universe,
        "config_path": str(config_path) if config_path else "",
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
        "variation": variation,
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
