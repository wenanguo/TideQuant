"""多 run 横向对比：共同区间对齐、指标重算、参数差异。

对比的可比性优先：各 run 的区间可能不同，因此统一取日期交集作为「共同区间」，
在该区间上**重算**指标与曲线，避免直接比较不同区间上的数字。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from tidequant.runs import run_root


def load_run_payloads(run_ids: list[str], root: Path | None = None) -> list[dict]:
    """读取每个 run 的 summary 与组合日报；缺失项记入 errors 而不抛出。"""
    base = run_root(root)
    payloads: list[dict] = []
    for run_id in run_ids:
        run_dir = base / run_id
        errors: list[str] = []
        summary: dict[str, Any] = {}
        frame = pd.DataFrame()
        summary_path = run_dir / "summary.json"
        if summary_path.is_file():
            import json

            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        else:
            errors.append("缺少 summary.json")
        report_path = run_dir / "report_normal.csv"
        if report_path.is_file():
            frame = pd.read_csv(report_path, index_col=0, parse_dates=True)
        else:
            errors.append("缺少 report_normal.csv")
        payloads.append(
            {
                "run_id": run_id,
                "summary": summary,
                "config": summary.get("config") or {},
                "frame": frame,
                "errors": errors,
            }
        )
    return payloads


def common_window(payloads: list[dict]) -> tuple[pd.Timestamp, pd.Timestamp]:
    """所有 run 的日期交集；为空则报错并列出各 run 的原始区间。"""
    usable = [p for p in payloads if not p.get("errors")]
    if not usable:
        raise ValueError("没有可对比的 run（都缺少必要的产物文件）")
    index = usable[0]["frame"].index
    for payload in usable[1:]:
        index = index.intersection(payload["frame"].index)
    if len(index) == 0:
        spans = ", ".join(
            f"{p['run_id']}: {p['frame'].index.min().date()}~{p['frame'].index.max().date()}"
            for p in usable
            if not p["frame"].empty
        )
        raise ValueError(f"各 run 没有共同日期区间，无法对比（{spans}）")
    return index.min(), index.max()


def align_frames(payloads: list[dict], start: pd.Timestamp, end: pd.Timestamp) -> dict[str, pd.DataFrame]:
    """把各 run 的组合日报裁剪到共同区间。"""
    frames: dict[str, pd.DataFrame] = {}
    for payload in payloads:
        if payload.get("errors") or payload["frame"].empty:
            continue
        frames[payload["run_id"]] = payload["frame"].loc[
            (payload["frame"].index >= start) & (payload["frame"].index <= end)
        ]
    return frames


def recompute_metrics(frames: dict[str, pd.DataFrame]) -> dict[str, dict]:
    """在共同区间上重算组合指标。"""
    from tidequant.evaluate import portfolio_metrics

    metrics: dict[str, dict] = {}
    for run_id, frame in frames.items():
        if frame.empty:
            continue
        metrics[run_id] = portfolio_metrics(frame)
    return metrics


def parameter_differences(payloads: list[dict]) -> list[dict]:
    """深比较各 run 的配置，只返回有差异的键。"""
    if len(payloads) < 2:
        return []
    keys: list[str] = []
    for payload in payloads:
        _collect_paths(payload.get("config") or {}, "", keys)
    differences = []
    for key in keys:
        values = {payload["run_id"]: _lookup(payload.get("config") or {}, key) for payload in payloads}
        if len({json_key(value) for value in values.values()}) > 1:
            differences.append({"key": key, "values": values})
    return differences


def json_key(value: Any) -> str:
    return repr(value)


def _collect_paths(node: Any, prefix: str, out: list[str]) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            _collect_paths(value, path, out)
    else:
        if prefix not in out:
            out.append(prefix)


def _lookup(config: Any, path: str) -> Any:
    node = config
    for part in path.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        else:
            return None
    return node


def build_compare(run_ids: list[str], root: Path | None = None) -> dict:
    """组装对比页所需的数据。"""
    if not run_ids:
        raise ValueError("没有选中任何 run")
    payloads = load_run_payloads(run_ids, root)
    start, end = common_window(payloads)
    frames = align_frames(payloads, start, end)
    metrics = recompute_metrics(frames)
    differences = parameter_differences(payloads)
    warnings = [f"{payload['run_id']}: {'、'.join(payload['errors'])}" for payload in payloads if payload["errors"]]
    spans = {
        payload["run_id"]: (
            f"{payload['frame'].index.min().date()} ~ {payload['frame'].index.max().date()}"
            if not payload["frame"].empty
            else "—"
        )
        for payload in payloads
    }
    return {
        "run_ids": run_ids,
        "window": (start, end),
        "spans": spans,
        "payloads": payloads,
        "frames": frames,
        "metrics": metrics,
        "differences": differences,
        "warnings": warnings,
    }
