"""嵌套参数搜索：在每个 walk-forward 窗口**内部**用 valid 段选参，再用 test 段评估。

为什么需要它：本项目已经五次观察到「valid 段的最优参数在样本外落败」。原因很简单 ——
在**固定**的时间切分上选参，选到的是「恰好适合这段行情的参数」。

嵌套搜索的做法（每个窗口独立）：

```
窗口 W:  train(W.train) → 模型
         ├─ 在 W.valid 上评估全部参数组合 → 选出 IR 最高的那组
         └─ 用选中的那组在 W.test 上评估    → 这才是诚实的样本外成绩
```

最后聚合：各窗口「选中组合」的 test 表现（均值 / 最小 / 胜率）、以及**选择稳定性**
（各窗口选的是不是同一组参数 —— 如果每个窗口都选不同的，说明参数本身就不稳定）。

这样得到的两个结论：
1. **这套「在窗口内选参」的流程本身值多少钱**（vs 固定参数基线）
2. **参数是否真的存在**（跨窗口的选择频率）
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from tidequant.config import ExperimentConfig


def select_best_combo(results: list[dict], metric: str = "information_ratio") -> dict:
    """按给定指标在 valid 段选出最优组合（缺失指标的组合排在最后）。"""
    best = None
    best_value = None
    for item in results:
        value = (item.get("valid") or {}).get(metric)
        if not isinstance(value, (int, float)):
            continue
        if best_value is None or value > best_value:
            best, best_value = item, float(value)
    if best is not None:
        return best
    return results[0] if results else {}


def aggregate_selection(window_rows: list[dict], metric: str = "information_ratio") -> dict[str, Any]:
    """聚合各窗口「选中组合」的 test 表现与选择稳定性。"""
    selected: list[dict] = []
    for row in window_rows:
        best = select_best_combo(row.get("results", []), metric)
        if not best:
            continue
        selected.append(
            {
                "window_index": row.get("window_index"),
                "params": best.get("params"),
                "valid": best.get("valid"),
                "test": best.get("test"),
            }
        )

    def _collect(section: str, key: str) -> list[float]:
        values = []
        for item in selected:
            value = (item.get(section) or {}).get(key)
            if isinstance(value, (int, float)) and value == value:
                values.append(float(value))
        return values

    test_values = _collect("test", metric)
    choices: dict[str, int] = {}
    for item in selected:
        key = json.dumps(item.get("params"), ensure_ascii=False, sort_keys=True)
        choices[key] = choices.get(key, 0) + 1
    top_choice_key = max(choices, key=lambda k: choices[k]) if choices else None

    out: dict[str, Any] = {
        "metric": metric,
        "n_windows": len(selected),
        "selected_test_mean": sum(test_values) / len(test_values) if test_values else None,
        "selected_test_min": min(test_values) if test_values else None,
        "selected_test_max": max(test_values) if test_values else None,
        "selection_counts": choices,
        "top_choice": json.loads(top_choice_key) if top_choice_key else None,
        "top_choice_frequency": (choices[top_choice_key] / len(selected)) if (top_choice_key and selected) else None,
        "selected": selected,
    }
    if test_values:
        out["selected_test_win_rate"] = sum(1 for v in test_values if v > 0) / len(test_values)
    return out


@dataclass
class NestedResult:
    """一次嵌套搜索的结果。"""

    nested_id: str
    summary: dict = field(default_factory=dict)
    nested_dir: Path | None = None


def _evaluate_window_in_subprocess(
    cfg: ExperimentConfig,
    config_path: Path,
    window: dict,
    grid: list[dict],
) -> dict:
    """在独立子进程里评估一个窗口（训练一次，全部组合在 valid/test 上各跑一次）。"""
    cmd = [
        sys.executable,
        "-m",
        "tidequant._worker",
        "--mode",
        "nested",
        "--config",
        str(config_path),
        "--train",
        *window["train"],
        "--valid",
        *window["valid"],
        "--test",
        *window["test"],
        "--grid",
        json.dumps(grid, ensure_ascii=False),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    marker = "__TQ_RESULT__"
    for line in (proc.stdout or "").splitlines():
        if line.startswith(marker):
            return json.loads(line[len(marker) :])
    tail = (proc.stderr or proc.stdout or "")[-800:]
    raise RuntimeError(f"子进程评估失败 (exit={proc.returncode}): {tail}")


def run_nested_search(
    cfg: ExperimentConfig,
    config_path: Path,
    root: Path | None = None,
) -> NestedResult:
    """逐窗口做「窗口内选参 → test 评估」。"""
    from tidequant.robustness import resolve_windows
    from tidequant.runs import run_root
    from tidequant.sweep import expand_grid

    windows = resolve_windows(cfg)
    grid = expand_grid(cfg.sweep.params)
    config_path = Path(config_path).resolve()

    nested_id = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{cfg.experiment.name}-nested"
    nested_dir = run_root(root) / "nested" / nested_id
    nested_dir.mkdir(parents=True, exist_ok=True)

    window_rows: list[dict] = []
    for index, window in enumerate(windows):
        results = _evaluate_window_in_subprocess(cfg, config_path, window, grid)
        window_rows.append({"window_index": index, "window": window, "results": results})

    metric = cfg.sweep.select_by
    aggregate = aggregate_selection(window_rows, metric)
    summary = {
        "nested_id": nested_id,
        "experiment": cfg.experiment.name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "metric": metric,
        "grid": cfg.sweep.params,
        "n_windows": len(windows),
        "windows": window_rows,
        "selection": aggregate,
    }

    (nested_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    from tidequant.html_report import write_nested_report

    write_nested_report(nested_dir, summary)
    return NestedResult(nested_id=nested_id, summary=summary, nested_dir=nested_dir)
