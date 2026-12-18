"""Web API 路由：把任务队列与实验列表暴露成 HTTP。

**不重写研究逻辑** —— 只调 ``JobQueue`` 与 ``experiments`` 适配层。
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from tidequant.web.experiments import METRIC_KEYS, get_experiment, list_experiments, to_dict
from tidequant.web.jobs import JOB_KINDS, JobQueue


class JobRequest(BaseModel):
    """``POST /api/jobs`` 的请求体。"""

    kind: str
    config: str
    overrides: list[str] = Field(default_factory=list)
    flags: dict[str, str | bool] = Field(default_factory=dict)


def _resolve_config(config: str, configs_dir: Path) -> Path:
    """把请求里的配置路径解析成真实文件；禁止 ``..`` 逃逸出仓库根。

    ``config`` 约定为**相对仓库根**（如 ``configs/baseline_lightgbm.yaml``）。
    """
    root = configs_dir.parent.resolve()
    candidate = Path(config)
    if candidate.is_absolute():
        resolved = candidate.resolve()
    else:
        resolved = (root / candidate).resolve()
    if resolved != root and root not in resolved.parents:
        raise HTTPException(status_code=400, detail=f"配置路径越界: {config}")
    if not resolved.is_file():
        raise HTTPException(status_code=400, detail=f"配置文件不存在: {config}")
    return resolved


def _read_config_info(path: Path, configs_dir: Path) -> dict[str, Any]:
    """读一个 YAML 配置的摘要（数据集 / 股票池 / 策略参数）。"""
    root = configs_dir.parent.resolve()
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, yaml.YAMLError):
        payload = None
    if not isinstance(payload, dict):
        payload = {}
    data = payload.get("data") or {}
    strategy = payload.get("strategy") or {}
    try:
        relative = path.resolve().relative_to(root).as_posix()
    except ValueError:
        relative = path.name
    return {
        "path": relative,
        "name": path.name,
        "provider_uri": data.get("provider_uri") or None,
        "universe": data.get("universe") or None,
        "strategy": strategy if isinstance(strategy, dict) else {},
    }


def build_api_router(queue: JobQueue, runs_root: Path, configs_dir: Path) -> APIRouter:
    """构造 API 路由（``/api/health`` 由 app.py 提供）。"""
    router = APIRouter(prefix="/api")

    @router.get("/configs")
    def configs() -> list[dict[str, Any]]:
        if not configs_dir.is_dir():
            return []
        files = sorted(p for p in configs_dir.iterdir() if p.is_file() and p.suffix in {".yaml", ".yml"})
        return [_read_config_info(path, configs_dir) for path in files]

    # ---------- 任务 ----------

    @router.get("/jobs")
    def list_jobs() -> list[dict[str, Any]]:
        return [asdict(job) for job in queue.list()]

    @router.post("/jobs", status_code=201)
    async def create_job(request: JobRequest) -> dict[str, Any]:
        if request.kind not in JOB_KINDS:
            raise HTTPException(status_code=400, detail=f"未知的任务类型: {request.kind}")
        _resolve_config(request.config, configs_dir)
        try:
            job = await queue.submit(request.kind, request.config, request.overrides, request.flags)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return asdict(job)

    @router.get("/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        job = queue.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"任务不存在: {job_id}")
        return asdict(job)

    @router.get("/jobs/{job_id}/log")
    def job_log(job_id: str, offset: int = Query(0, ge=0)) -> dict[str, Any]:
        if queue.get(job_id) is None:
            raise HTTPException(status_code=404, detail=f"任务不存在: {job_id}")
        return queue.read_log(job_id, offset)

    @router.post("/jobs/{job_id}/cancel")
    async def cancel_job(job_id: str) -> dict[str, bool]:
        return {"ok": await queue.cancel(job_id)}

    # ---------- 实验 ----------

    @router.get("/experiments")
    def experiments(
        kind: str | None = None,
        provider_uri: str | None = None,
        universe: str | None = None,
        config_path: str | None = None,
        sort_by: str | None = None,
    ) -> list[dict[str, Any]]:
        entries = list_experiments(runs_root)
        if kind:
            entries = [e for e in entries if e.kind == kind]
        if provider_uri:
            entries = [e for e in entries if e.provider_uri == provider_uri]
        if universe:
            entries = [e for e in entries if e.universe == universe]
        if config_path:
            entries = [e for e in entries if e.config_path == config_path]
        if sort_by in METRIC_KEYS:
            # 降序（max_drawdown 也是「越大越好」：-0.25 > -0.33）；None 排最后
            entries.sort(
                key=lambda e: (
                    e.metrics.get(sort_by) is None,
                    -(e.metrics.get(sort_by) or 0.0),
                )
            )
        elif sort_by == "created_at":
            entries.sort(key=lambda e: e.created_at or "", reverse=True)
        # 非法 sort_by 直接忽略（保持默认的创建时间倒序）
        return [to_dict(entry) for entry in entries]

    @router.get("/experiments/{kind}/{exp_id}")
    def experiment_detail(kind: str, exp_id: str) -> dict[str, Any]:
        entry = get_experiment(kind, exp_id, runs_root)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"实验不存在: {kind}/{exp_id}")
        return to_dict(entry)

    @router.get("/compare")
    def compare(ids: str = Query(..., description="逗号分隔的实验 id")) -> dict[str, Any]:
        wanted = [item.strip() for item in ids.split(",") if item.strip()]
        by_id = {entry.id: entry for entry in list_experiments(runs_root)}
        entries = [to_dict(by_id[exp_id]) for exp_id in wanted if exp_id in by_id]
        return {"entries": entries}

    return router
