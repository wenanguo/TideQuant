"""Web 任务队列的测试。"""

from __future__ import annotations

import asyncio
import sys

import pytest

from tidequant.web.jobs import KIND_FLAGS, Job, JobQueue


def _queue(tmp_path, prefix):
    return JobQueue(tmp_path / "jobs", command_prefix=prefix, poll_interval=0.05)


def test_build_command_run_with_tag_and_overrides(tmp_path):
    q = _queue(tmp_path, [sys.executable, "-c", "pass"])
    job = Job(
        id="j1",
        kind="run",
        config="configs/a.yaml",
        overrides=["strategy.kwargs.topk=30"],
        flags={"tag": "mytag"},
        status="queued",
        created_at="2026-01-01T00:00:00",
    )
    cmd = q.build_command(job)
    # 前缀原样保留，其后依次是 kind、config、flags、overrides
    assert cmd[:3] == [sys.executable, "-c", "pass"]
    assert cmd[3:5] == ["run", "configs/a.yaml"]
    assert "--tag" in cmd and cmd[cmd.index("--tag") + 1] == "mytag"
    assert cmd.count("--override") == 1
    assert cmd[cmd.index("--override") + 1] == "strategy.kwargs.topk=30"


def test_build_command_rejects_flag_not_allowed_for_kind(tmp_path):
    q = _queue(tmp_path, [sys.executable, "-c", "pass"])
    with pytest.raises(ValueError):
        q.build_command(
            Job(
                id="j",
                kind="nested",
                config="c.yaml",
                overrides=[],
                flags={"tag": "x"},
                status="queued",
                created_at="t",
            )
        )


@pytest.mark.asyncio
async def test_second_job_stays_queued_while_first_runs(tmp_path):
    # 用一个睡 1 秒的假命令当第一个任务
    q = _queue(tmp_path, [sys.executable, "-c", "import time; time.sleep(1)"])
    await q.start()
    try:
        first = await q.submit("run", "configs/a.yaml")
        second = await q.submit("run", "configs/b.yaml")
        await asyncio.sleep(0.2)
        assert q.get(first.id).status == "running"
        assert q.get(second.id).status == "queued"
    finally:
        await q.stop()


@pytest.mark.asyncio
async def test_job_succeeds_and_artifact_id_parsed(tmp_path):
    script = "print('run_id: 20260101-000000-expA')"
    q = _queue(tmp_path, [sys.executable, "-c", script])
    await q.start()
    try:
        job = await q.submit("run", "configs/a.yaml")
        for _ in range(100):
            if q.get(job.id).status in {"succeeded", "failed"}:
                break
            await asyncio.sleep(0.05)
        done = q.get(job.id)
        assert done.status == "succeeded"
        assert done.exit_code == 0
        assert done.artifact_id == "20260101-000000-expA"
    finally:
        await q.stop()


@pytest.mark.asyncio
async def test_failed_job_records_exit_code(tmp_path):
    q = _queue(tmp_path, [sys.executable, "-c", "raise SystemExit(3)"])
    await q.start()
    try:
        job = await q.submit("run", "configs/a.yaml")
        for _ in range(100):
            if q.get(job.id).status in {"succeeded", "failed"}:
                break
            await asyncio.sleep(0.05)
        assert q.get(job.id).status == "failed"
        assert q.get(job.id).exit_code == 3
    finally:
        await q.stop()


@pytest.mark.asyncio
async def test_cancel_queued_job(tmp_path):
    q = _queue(tmp_path, [sys.executable, "-c", "import time; time.sleep(5)"])
    await q.start()
    try:
        first = await q.submit("run", "configs/a.yaml")
        second = await q.submit("run", "configs/b.yaml")
        await asyncio.sleep(0.2)
        assert q.get(first.id).status == "running"
        assert await q.cancel(second.id) is True
        assert q.get(second.id).status == "cancelled"
    finally:
        await q.stop()


@pytest.mark.asyncio
async def test_cancel_running_job_marks_note(tmp_path):
    q = _queue(tmp_path, [sys.executable, "-c", "import time; time.sleep(30)"])
    await q.start()
    try:
        job = await q.submit("run", "configs/a.yaml")
        await asyncio.sleep(0.3)
        assert q.get(job.id).status == "running"
        assert await q.cancel(job.id) is True
        cancelled = q.get(job.id)
        assert cancelled.status == "cancelled"
        assert cancelled.note and "不完整" in cancelled.note
    finally:
        await q.stop()


def test_read_log_handles_non_utf8_bytes(tmp_path):
    q = _queue(tmp_path, [sys.executable, "-c", "pass"])
    log = tmp_path / "jobs" / "j" / "log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_bytes(b"ok\n\xff\xfe bad\n")
    out = q.read_log("j")
    assert "ok" in out["text"]
    assert out["next_offset"] > 0


def test_restart_marks_unfinished_jobs_interrupted(tmp_path):
    q = _queue(tmp_path, [sys.executable, "-c", "pass"])
    job = Job(id="j", kind="run", config="c.yaml", overrides=[], flags={}, status="running", created_at="t")
    q._persist(job)
    q2 = _queue(tmp_path, [sys.executable, "-c", "pass"])
    q2.load_existing()
    assert q2.get("j").status == "interrupted"


def test_kind_flags_table_covers_all_kinds():
    assert set(KIND_FLAGS) == {"run", "sweep", "robust", "nested", "decay"}


def test_default_command_prefix_uses_current_interpreter(tmp_path):
    """默认前缀必须用当前解释器 + ``-m tidequant``。

    否则子进程会试图把 ``-m`` 当成可执行文件 —— 用假前缀的测试抓不到这个。
    """
    q = JobQueue(tmp_path / "jobs")
    assert q.command_prefix[0] == sys.executable
    assert q.command_prefix[1:] == ["-m", "tidequant"]


@pytest.mark.asyncio
async def test_spawn_failure_fails_job_and_worker_survives(tmp_path):
    """子进程起不来（可执行文件不存在）时：任务必须变 failed，worker 不能死。

    否则一次坏任务会让整个队列永久停止，后续任务永远排队。
    """
    q = _queue(tmp_path, ["definitely-not-a-real-executable-xyz"])
    await q.start()
    try:
        bad = await q.submit("run", "configs/a.yaml")
        for _ in range(100):
            if q.get(bad.id).status in {"succeeded", "failed"}:
                break
            await asyncio.sleep(0.05)
        assert q.get(bad.id).status == "failed"
        assert q.get(bad.id).note  # 必须说明原因

        # worker 还活着：后续任务能正常跑完
        q.command_prefix = [sys.executable, "-c", "pass"]
        good = await q.submit("run", "configs/b.yaml")
        for _ in range(100):
            if q.get(good.id).status in {"succeeded", "failed"}:
                break
            await asyncio.sleep(0.05)
        assert q.get(good.id).status == "succeeded"
    finally:
        await q.stop()
