"""Web 界面的串行任务队列。

⚠ **并发上限固定为 1** —— 本机只有约 3 GB 可用内存，并发跑实验会触发
LightGBM 内存错误。这是硬约束，不做成可配置项。

任务用**子进程**跑 ``tq`` CLI（而不是在 Web 进程里直接调函数）：
日志天然可捕获、任务崩了不会拖死 Web 进程、内存隔离。
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

JOB_KINDS = ("run", "sweep", "robust", "nested", "decay")

# 每种 kind 允许的额外参数：key → (CLI flag, 是否为布尔开关)
KIND_FLAGS: dict[str, dict[str, tuple[str, bool]]] = {
    "run": {"tag": ("--tag", False)},
    "sweep": {"include_test": ("--include-test", True)},
    "robust": {"seeds": ("--seeds", False), "windows": ("--windows", False)},
    "nested": {},
    "decay": {"horizons": ("--horizons", False)},
}

_TERMINAL = {"succeeded", "failed", "cancelled", "interrupted"}
_ARTIFACT_RE = re.compile(r"^(?:run_id|robust_id|sweep_id|nested_id):\s*(\S+)", re.MULTILINE)
_LOG_TAIL_BYTES = 64 * 1024


@dataclass
class Job:
    """一个排队/运行中的任务。"""

    id: str
    kind: str
    config: str
    overrides: list[str] = field(default_factory=list)
    flags: dict[str, str | bool] = field(default_factory=dict)
    status: str = "queued"
    created_at: str = ""
    started_at: str | None = None
    finished_at: str | None = None
    exit_code: int | None = None
    artifact_id: str | None = None
    log_path: str = ""
    note: str | None = None


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


class JobQueue:
    """串行任务队列（同一时刻只跑一个）。"""

    def __init__(
        self,
        jobs_dir: Path,
        command_prefix: list[str] | None = None,
        poll_interval: float = 0.5,
        cwd: Path | None = None,
    ) -> None:
        self.jobs_dir = Path(jobs_dir)
        # 默认用当前解释器 + ``-m tidequant``（Task 1 的 __main__.py），
        # 不依赖 console script ``tq`` 在 PATH 里的位置
        self.command_prefix = list(command_prefix) if command_prefix else [sys.executable, "-m", "tidequant"]
        self.poll_interval = poll_interval
        # 子进程必须从仓库根跑：configs/a.yaml 这类相对路径才能解析
        self.cwd = Path(cwd) if cwd is not None else Path.cwd()
        self._jobs: dict[str, Job] = {}
        self._procs: dict[str, asyncio.subprocess.Process] = {}
        self._queue: asyncio.Queue[str | None] | None = None
        self._worker: asyncio.Task | None = None

    # ---------- 路径 ----------

    def _job_dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id

    def _log_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "log"

    def _meta_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "job.json"

    # ---------- 持久化 ----------

    def _persist(self, job: Job) -> None:
        directory = self._job_dir(job.id)
        directory.mkdir(parents=True, exist_ok=True)
        if not job.log_path:
            job.log_path = str(self._log_path(job.id))
        self._meta_path(job.id).write_text(
            json.dumps(asdict(job), ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )

    def load_existing(self) -> None:
        """启动时扫盘：把上次没跑完的任务标记为 ``interrupted``（不自动重跑）。"""
        if not self.jobs_dir.is_dir():
            return
        for meta in sorted(self.jobs_dir.glob("*/job.json")):
            try:
                payload = json.loads(meta.read_text(encoding="utf-8", errors="replace"))
            except (OSError, ValueError):
                continue
            if not isinstance(payload, dict):
                continue
            try:
                job = Job(**{k: v for k, v in payload.items() if k in Job.__dataclass_fields__})
            except TypeError:
                continue
            if job.status in {"queued", "running"}:
                job.status = "interrupted"
                job.note = "Web 进程重启时该任务未完成（不自动重跑）"
                job.finished_at = _now()
                self._persist(job)
            self._jobs[job.id] = job

    # ---------- 命令构造 ----------

    def build_command(self, job: Job) -> list[str]:
        """构造子进程命令行；不允许的 flag 直接报错。"""
        allowed = KIND_FLAGS.get(job.kind)
        if allowed is None:
            raise ValueError(f"未知的任务类型: {job.kind}")
        unknown = sorted(set(job.flags) - set(allowed))
        if unknown:
            raise ValueError(f"任务类型 {job.kind} 不接受参数: {', '.join(unknown)}")

        command = [*self.command_prefix, job.kind, job.config]
        for key, value in job.flags.items():
            flag, is_bool = allowed[key]
            if is_bool:
                if value:
                    command.append(flag)
            elif value not in (None, ""):
                command.extend([flag, str(value)])
        for override in job.overrides:
            command.extend(["--override", override])
        return command

    # ---------- 查询 ----------

    def list(self) -> list[Job]:
        return sorted(self._jobs.values(), key=lambda job: job.created_at, reverse=True)

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def read_log(self, job_id: str, offset: int = 0) -> dict[str, Any]:
        """读日志增量；非 UTF-8 字节用 replace 兜底（Windows 控制台默认 GBK）。"""
        path = self._log_path(job_id)
        job = self._jobs.get(job_id)
        eof = job is None or job.status in _TERMINAL
        if not path.is_file():
            return {"text": "", "next_offset": offset, "eof": eof}
        with path.open("rb") as handle:
            handle.seek(max(offset, 0))
            data = handle.read()
        return {
            "text": data.decode("utf-8", errors="replace"),
            "next_offset": max(offset, 0) + len(data),
            "eof": eof,
        }

    # ---------- 提交 / 取消 ----------

    async def submit(
        self,
        kind: str,
        config: str,
        overrides: list[str] | None = None,
        flags: dict[str, str | bool] | None = None,
    ) -> Job:
        if kind not in JOB_KINDS:
            raise ValueError(f"未知的任务类型: {kind}")
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        job = Job(
            id=f"{stamp}-{kind}-{secrets.token_hex(3)}",
            kind=kind,
            config=config,
            overrides=list(overrides or []),
            flags=dict(flags or {}),
            status="queued",
            created_at=_now(),
        )
        self.build_command(job)  # 提前校验 flag，不合法就不入队
        self._jobs[job.id] = job
        self._persist(job)
        if self._queue is not None:
            await self._queue.put(job.id)
        return job

    async def cancel(self, job_id: str) -> bool:
        job = self._jobs.get(job_id)
        if job is None or job.status in _TERMINAL:
            return False
        if job.status == "queued":
            job.status = "cancelled"
            job.finished_at = _now()
            self._persist(job)
            return True

        process = self._procs.get(job_id)
        job.status = "cancelled"
        job.finished_at = _now()
        job.note = "任务被手动取消，产物可能不完整"
        self._persist(job)
        if process is not None:
            process.terminate()
        return True

    # ---------- worker ----------

    async def start(self) -> None:
        if self._worker is not None:
            return
        self._queue = asyncio.Queue()
        self._worker = asyncio.create_task(self._run_loop())

    async def stop(self) -> None:
        if self._worker is None or self._queue is None:
            return
        await self._queue.put(None)  # 哨兵：让 worker 退出
        worker, self._worker, self._queue = self._worker, None, None
        try:
            await asyncio.wait_for(worker, timeout=max(self.poll_interval * 20, 1.0))
        except (TimeoutError, asyncio.CancelledError):
            worker.cancel()
        except Exception:  # noqa: BLE001 - worker 已死时不要让 stop() 抛出去
            pass

    async def _run_loop(self) -> None:
        # 绑到局部变量：stop() 会把 self._queue 置 None，不能每轮重新读
        queue = self._queue
        if queue is None:
            return
        while True:
            job_id = await queue.get()
            if job_id is None:
                return
            job = self._jobs.get(job_id)
            if job is None or job.status != "queued":
                continue  # 排队期间被取消了
            try:
                await self._execute(job)
            except Exception as exc:  # noqa: BLE001 - 单个任务出错不能杀掉队列
                job.status = "failed"
                job.finished_at = _now()
                job.note = f"任务执行时发生未预期错误: {exc!r}"
                self._persist(job)

    async def _execute(self, job: Job) -> None:
        job.status = "running"
        job.started_at = _now()
        self._persist(job)

        log_path = self._log_path(job.id)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}

        try:
            command = self.build_command(job)
        except ValueError as exc:
            job.status = "failed"
            job.exit_code = -1
            job.finished_at = _now()
            job.note = str(exc)
            self._persist(job)
            return

        with log_path.open("ab") as handle:
            try:
                process = await asyncio.create_subprocess_exec(
                    *command,
                    stdout=handle,
                    stderr=asyncio.subprocess.STDOUT,
                    cwd=str(self.cwd),
                    env=env,
                )
            except OSError as exc:
                # 可执行文件不存在 / 无法启动 —— 不能让任务永远卡在 running
                job.status = "failed"
                job.exit_code = -1
                job.finished_at = _now()
                job.note = f"无法启动子进程: {exc}"
                self._persist(job)
                return

            self._procs[job.id] = process
            # ⚠ 取消竞态：cancel() 可能在进程创建之前就到了，
            #   此时进程已经跑起来了，必须补一刀，否则用户以为取消了却还在跑 25 分钟
            if job.status == "cancelled":
                process.terminate()
            try:
                code = await process.wait()
            finally:
                self._procs.pop(job.id, None)
                # ⚠ Windows 上：asyncio 的 Process.__del__ 会在 GC 时调 poll()，
                #   若 transport 已被关闭就会抛 `WinError 6`（未捕获异常，污染测试输出）。
                #   显式关掉 transport。
                transport = getattr(process, "_transport", None)
                if transport is not None:
                    try:
                        transport.close()
                    except Exception:  # noqa: BLE001 - 清理失败不应影响任务结果
                        pass

        if job.status == "cancelled":
            return  # cancel() 已经写过状态与 note

        job.exit_code = code
        job.finished_at = _now()
        job.status = "succeeded" if code == 0 else "failed"
        job.artifact_id = self._parse_artifact_id(log_path)
        self._persist(job)

    @staticmethod
    def _parse_artifact_id(log_path: Path) -> str | None:
        """从日志尾部抓 ``run_id:`` / ``robust_id:`` / ``sweep_id:`` / ``nested_id:``。"""
        if not log_path.is_file():
            return None
        try:
            size = log_path.stat().st_size
            with log_path.open("rb") as handle:
                handle.seek(max(size - _LOG_TAIL_BYTES, 0))
                tail = handle.read().decode("utf-8", errors="replace")
        except OSError:
            return None
        match = _ARTIFACT_RE.search(tail)
        return match.group(1) if match else None
