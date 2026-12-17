"""TideQuant Web 界面的 FastAPI 应用。

只做「把 CLI 的能力暴露成 HTTP」—— 研究逻辑仍在 ``tidequant.*`` 里，
这里不重写任何计算。
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from tidequant.data.status import canonical_provider_dir
from tidequant.runtime import check_environment
from tidequant.web.api import build_api_router
from tidequant.web.jobs import JobQueue


def create_app(
    jobs_dir: Path | None = None,
    runs_root: Path | None = None,
    configs_dir: Path | None = None,
) -> FastAPI:
    """构造 FastAPI 应用。"""
    configs = Path(configs_dir) if configs_dir is not None else Path.cwd() / "configs"
    runs = Path(runs_root) if runs_root is not None else Path.cwd() / "runs"
    jobs = Path(jobs_dir) if jobs_dir is not None else Path.cwd() / ".tidequant" / "web" / "jobs"

    # 子进程从仓库根跑，configs/a.yaml 这类相对路径才能解析
    queue = JobQueue(jobs, cwd=configs.parent)
    queue.load_existing()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await queue.start()
        try:
            yield
        finally:
            await queue.stop()

    app = FastAPI(title="TideQuant", lifespan=lifespan)
    app.state.jobs_dir = jobs
    app.state.runs_root = runs
    app.state.configs_dir = configs
    app.state.queue = queue

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        """环境与数据自检（复用 ``tq doctor`` 的逻辑）。"""
        results = check_environment(canonical_provider_dir())
        checks = [{"name": item.name, "ok": item.ok, "detail": item.detail} for item in results]
        return {"checks": checks, "ok": all(item.ok for item in results)}

    app.include_router(build_api_router(queue, runs, configs))
    return app
