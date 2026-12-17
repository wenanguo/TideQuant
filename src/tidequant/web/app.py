"""TideQuant Web 界面的 FastAPI 应用。

只做「把 CLI 的能力暴露成 HTTP」—— 研究逻辑仍在 ``tidequant.*`` 里，
这里不重写任何计算。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI

from tidequant.data.status import canonical_provider_dir
from tidequant.runtime import check_environment


def create_app(
    jobs_dir: Path | None = None,
    runs_root: Path | None = None,
) -> FastAPI:
    """构造 FastAPI 应用。

    ``jobs_dir`` / ``runs_root`` 留作后续任务（任务队列、实验列表）使用，
    这里只保存，不做处理。
    """
    app = FastAPI(title="TideQuant")
    app.state.jobs_dir = Path(jobs_dir) if jobs_dir is not None else Path.cwd() / ".tidequant" / "web" / "jobs"
    app.state.runs_root = Path(runs_root) if runs_root is not None else Path.cwd() / "runs"

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        """环境与数据自检（复用 ``tq doctor`` 的逻辑）。"""
        results = check_environment(canonical_provider_dir())
        checks = [{"name": item.name, "ok": item.ok, "detail": item.detail} for item in results]
        return {"checks": checks, "ok": all(item.ok for item in results)}

    return app
