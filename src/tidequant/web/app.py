"""TideQuant Web 界面的 FastAPI 应用。

只做「把 CLI 的能力暴露成 HTTP」—— 研究逻辑仍在 ``tidequant.*`` 里，
这里不重写任何计算。
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from tidequant.data.status import canonical_provider_dir
from tidequant.runtime import check_environment
from tidequant.web.api import build_api_router
from tidequant.web.jobs import JobQueue


def create_app(
    jobs_dir: Path | None = None,
    runs_root: Path | None = None,
    configs_dir: Path | None = None,
    frontend_dir: Path | None = None,
) -> FastAPI:
    """构造 FastAPI 应用。

    ``frontend_dir`` 指向 Next 静态导出产物（``web/out``）；存在时挂到 ``/``，
    使生产环境只需要一个进程（``tq web``）。
    """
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

    # 已生成的 HTML 报告直接复用（不重做图表）
    runs.mkdir(parents=True, exist_ok=True)
    app.mount("/reports", StaticFiles(directory=str(runs)), name="reports")

    # 开发时前端跑在 :3000，需要跨域调后端
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ⚠ 前端**最后**挂载（挂在 / 上）—— 否则会吃掉 /api 与 /reports
    frontend = Path(frontend_dir) if frontend_dir is not None else Path.cwd() / "web" / "out"
    if frontend.is_dir():
        app.mount("/", StaticFiles(directory=str(frontend), html=True), name="frontend")
    return app
