"""把 ``runs/`` 下四种产物统一成 Web 界面用的实验条目。

⚠ 四种 summary 的字段位置**不一致**（实测），适配层负责抹平：

| 类型 | 数据集字段 | 指标来源 | 最差/胜率 |
|---|---|---|---|
| run | ``config.data.provider_uri`` | ``portfolio`` | 无 |
| robust | 顶层 ``provider_uri`` | ``stats[*].mean`` / ``[*].min`` | ``win_rate_annualized`` |
| sweep | 无（继承配置） | ``best.portfolio`` | 无 |
| nested | 无 | ``selection.selected[*].test`` 聚合 | ``selection.selected_test_win_rate`` |

**以扫描目录为真相** —— ``index.jsonl`` 里有指向已删除目录的悬空条目（实测），
所以它只用来补充 ``created_at``，不作为条目来源。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

METRIC_KEYS = (
    "annualized_return",
    "information_ratio",
    "max_drawdown",
    "avg_turnover",
    "gross_annualized_return",
    "excess_annualized_return",
)

# kind → runs/ 下的子目录名（run 直接在 runs/ 下）
_KIND_SUBDIR = {"robust": "robust", "sweep": "sweeps", "nested": "nested"}
_REPORT_NAME = {
    "run": "report.html",
    "robust": "robust.html",
    "sweep": "sweep.html",
    "nested": "nested.html",
}
_SCOPE = {
    "run": "single",
    "sweep": "single",
    "robust": "multi-window",
    "nested": "multi-window",
}
_ID_KEY = {"run": "run_id", "robust": "robust_id", "sweep": "sweep_id", "nested": "nested_id"}


@dataclass(frozen=True)
class ExperimentEntry:
    """一个实验（run / robust / sweep / nested）的统一视图。"""

    kind: str
    id: str
    name: str
    created_at: str | None
    provider_uri: str | None
    universe: str | None
    config_path: str | None
    scope: str
    metrics: dict[str, float | None] = field(default_factory=dict)
    worst: dict[str, float | None] = field(default_factory=dict)
    win_rate: float | None = None
    cost_sensitivity: list[dict] | None = None
    report_path: str | None = None


def _num(value: Any) -> float | None:
    """转成 float；不是数字（含 bool/NaN）就返回 None —— 绝不填 0。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return None if number != number else number


def _pick(source: dict, key: str) -> float | None:
    return _num(source.get(key)) if isinstance(source, dict) else None


def _provider_fields(summary: dict) -> tuple[str | None, str | None]:
    """数据集与股票池：先看顶层，再看 ``config.data``（run 放在后者）。"""
    data = (summary.get("config") or {}).get("data") or {}
    provider = summary.get("provider_uri") or data.get("provider_uri")
    universe = summary.get("universe") or data.get("universe")
    return (provider or None, universe or None)


def _metrics_from(source: dict | None) -> dict[str, float | None]:
    return {key: _pick(source or {}, key) for key in METRIC_KEYS}


def _nested_aggregates(summary: dict) -> tuple[dict[str, float | None], dict[str, float | None]]:
    """nested 没有 ``stats``：从 ``selection.selected[*].test`` 逐窗口聚合。"""
    selected = ((summary.get("selection") or {}).get("selected")) or []
    means: dict[str, float | None] = {}
    mins: dict[str, float | None] = {}
    for key in METRIC_KEYS:
        values = [_pick(item.get("test") or {}, key) for item in selected]
        numbers = [v for v in values if v is not None]
        if not numbers:
            means[key] = None
            mins[key] = None
        else:
            means[key] = sum(numbers) / len(numbers)
            mins[key] = min(numbers)
    return means, mins


def _load_json(path: Path) -> dict | None:
    """读 JSON；坏文件跳过（Windows 上可能有编码问题，用 replace 兜底）。"""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
        payload = json.loads(text)
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _index_created_at(runs_root: Path) -> dict[str, str]:
    """从 ``index.jsonl`` 取 ``run_id → created_at``（只作补充）。"""
    mapping: dict[str, str] = {}
    index_file = runs_root / "index.jsonl"
    if not index_file.is_file():
        return mapping
    try:
        text = index_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return mapping
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        run_id = row.get("run_id")
        created = row.get("created_at")
        if isinstance(run_id, str) and isinstance(created, str):
            mapping[run_id] = created
    return mapping


def _build_entry(
    kind: str,
    summary: dict,
    directory: Path,
    runs_root: Path,
    created_hint: dict[str, str],
) -> ExperimentEntry:
    exp_id = summary.get(_ID_KEY[kind]) or directory.name
    provider_uri, universe = _provider_fields(summary)
    created_at = summary.get("created_at") or created_hint.get(exp_id)

    worst: dict[str, float | None] = {}
    win_rate: float | None = None
    cost_sensitivity: list[dict] | None = None

    if kind == "run":
        metrics = _metrics_from(summary.get("portfolio"))
        rows = (summary.get("cost_sensitivity") or {}).get("rows")
        cost_sensitivity = rows if isinstance(rows, list) and rows else None
    elif kind == "robust":
        stats = summary.get("stats") or {}
        metrics = {key: _pick(stats.get(key) or {}, "mean") for key in METRIC_KEYS}
        worst = {key: _pick(stats.get(key) or {}, "min") for key in METRIC_KEYS}
        win_rate = _num(summary.get("win_rate_annualized"))
    elif kind == "sweep":
        metrics = _metrics_from((summary.get("best") or {}).get("portfolio"))
    else:  # nested
        metrics, worst = _nested_aggregates(summary)
        win_rate = _num((summary.get("selection") or {}).get("selected_test_win_rate"))

    report = directory / _REPORT_NAME[kind]
    report_path = None
    if report.is_file():
        report_path = report.relative_to(runs_root).as_posix()

    return ExperimentEntry(
        kind=kind,
        id=str(exp_id),
        name=str(summary.get("experiment") or directory.name),
        created_at=created_at if isinstance(created_at, str) else None,
        provider_uri=provider_uri,
        universe=universe,
        config_path=summary.get("config_path") or None,
        scope=_SCOPE[kind],
        metrics=metrics,
        worst=worst,
        win_rate=win_rate,
        cost_sensitivity=cost_sensitivity,
        report_path=report_path,
    )


def _iter_entries(runs_root: Path) -> list[ExperimentEntry]:
    if not runs_root.is_dir():
        return []
    created_hint = _index_created_at(runs_root)
    entries: list[ExperimentEntry] = []

    # run：runs/ 下的直接子目录（跳过 robust/sweeps/nested）
    for directory in sorted(runs_root.iterdir()):
        if not directory.is_dir() or directory.name in _KIND_SUBDIR.values():
            continue
        summary = _load_json(directory / "summary.json")
        if summary is not None:
            entries.append(_build_entry("run", summary, directory, runs_root, created_hint))

    for kind, subdir in _KIND_SUBDIR.items():
        parent = runs_root / subdir
        if not parent.is_dir():
            continue
        for directory in sorted(parent.iterdir()):
            if not directory.is_dir():
                continue
            summary = _load_json(directory / "summary.json")
            if summary is not None:
                entries.append(_build_entry(kind, summary, directory, runs_root, created_hint))

    return entries


def _sort_key(entry: ExperimentEntry) -> tuple[int, str]:
    """按 created_at 倒序；None 排最后。"""
    if entry.created_at is None:
        return (1, "")
    return (0, entry.created_at)


def list_experiments(runs_root: Path | None = None) -> list[ExperimentEntry]:
    """列出全部实验，按创建时间倒序（缺失时间的排最后）。"""
    root = Path(runs_root) if runs_root is not None else Path.cwd() / "runs"
    entries = _iter_entries(root)
    # created_at 倒序：用 (0, created_at) 升序的逆序无法把 None 放最后，
    # 因此分两段：有时间戳的倒序 + 没时间戳的保持原序。
    dated = [e for e in entries if e.created_at is not None]
    undated = [e for e in entries if e.created_at is None]
    dated.sort(key=lambda e: e.created_at or "", reverse=True)
    return dated + undated


def get_experiment(kind: str, exp_id: str, runs_root: Path | None = None) -> ExperimentEntry | None:
    """取单个实验；不存在返回 None。"""
    if kind not in _SCOPE:
        return None
    root = Path(runs_root) if runs_root is not None else Path.cwd() / "runs"
    for entry in _iter_entries(root):
        if entry.kind == kind and entry.id == exp_id:
            return entry
    return None


def to_dict(entry: ExperimentEntry) -> dict:
    """转成 JSON 友好的 dict（None 保持 None）。"""
    return {
        "kind": entry.kind,
        "id": entry.id,
        "name": entry.name,
        "created_at": entry.created_at,
        "provider_uri": entry.provider_uri,
        "universe": entry.universe,
        "config_path": entry.config_path,
        "scope": entry.scope,
        "metrics": entry.metrics,
        "worst": entry.worst,
        "win_rate": entry.win_rate,
        "cost_sensitivity": entry.cost_sensitivity,
        "report_path": entry.report_path,
    }
