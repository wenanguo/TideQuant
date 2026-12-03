"""运行归档：run_id、run 目录与运行索引。"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

_SAFE = re.compile(r"[^A-Za-z0-9_-]")


def new_run_id(experiment: str, tag: str | None = None, now: datetime | None = None) -> str:
    """生成 ``YYYYMMDD-HHMMSS-<experiment>[-<tag>]`` 形式的 run_id。"""
    moment = now or datetime.now()
    safe_experiment = _SAFE.sub("_", experiment)
    run_id = f"{moment.strftime('%Y%m%d-%H%M%S')}-{safe_experiment}"
    if tag:
        run_id = f"{run_id}-{_SAFE.sub('_', tag)}"
    return run_id


def run_root(root: Path | None = None) -> Path:
    """运行产物根目录。"""
    return Path(root) if root is not None else Path.cwd() / "runs"


def run_dir(run_id: str, root: Path | None = None) -> Path:
    """某个 run 的产物目录。"""
    return run_root(root) / run_id


def append_index(summary: dict[str, Any], root: Path | None = None) -> None:
    """把一次运行的结果追加到 ``runs/index.jsonl``。"""
    root_path = run_root(root)
    root_path.mkdir(parents=True, exist_ok=True)
    with (root_path / "index.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(summary, ensure_ascii=False, default=str) + "\n")


def iter_run_dirs(root: Path | None = None) -> list[Path]:
    """列出所有含 summary.json 的 run 目录（按 run_id 排序）。"""
    base = run_root(root)
    if not base.is_dir():
        return []
    dirs = [d for d in base.iterdir() if d.is_dir() and (d / "summary.json").is_file()]
    return sorted(dirs, key=lambda p: p.name)


def list_runs(root: Path | None = None) -> list[dict[str, Any]]:
    """列出历史运行（按写入顺序倒序）。"""
    index_file = run_root(root) / "index.jsonl"
    if not index_file.is_file():
        return []
    rows = []
    for line in index_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    rows.reverse()
    return rows
