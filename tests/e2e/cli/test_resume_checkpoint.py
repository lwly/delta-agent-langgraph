"""E2E：跨进程断点续跑（T08）——SIGKILL at confirm → resume 重现确认 → 完成后副作用恰 1。

场景 A：子进程 `delta-lg chat "写文件"` 运行至确认卡 → SIGKILL → 新进程
        `delta-lg resume <sid>`（stdin 应答 a）→ 运行完成，write_file 副作用计数 == 1。
场景 B：tools 执行中已落库 → 新实例 resume → ResultStore 回放不重跑（副作用 0）。

子进程与父进程通过 sqlite 检查点（~/.delta-lg/checkpoints.db，隔离 HOME）与
agent.db（tool_results / messages / sessions）交换状态。
"""

from __future__ import annotations

import asyncio
import os
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

CONFIRM_MARKER = "确认请求"
REPL_MARKER = "you:"
_POLL_TIMEOUT_S = 60.0
_CMD = [sys.executable, "-m", "delta_agent_langgraph_cli.main"]


def spawn_repl(tmp_path: Path, home: Path, env_extra: dict[str, str]) -> subprocess.Popen:
    """启动交互式 REPL 子进程（stdin 管道；任务经 REPL 输入以走到确认卡）。"""
    return subprocess.Popen(
        _CMD + ["chat"],
        cwd=str(tmp_path),
        env=cli_env(home, **env_extra),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )


def wait_for_marker(proc: subprocess.Popen, marker: str, timeout: float = _POLL_TIMEOUT_S) -> str:
    """轮询子进程 stdout 直到指定标记出现，返回已读缓冲。"""
    deadline = time.monotonic() + timeout
    buf = ""
    assert proc.stdout is not None
    while time.monotonic() < deadline:
        chunk = proc.stdout.read(1)
        if chunk:
            buf += chunk
            if marker in buf:
                return buf
        else:
            if proc.poll() is not None:
                raise RuntimeError(f"子进程提前退出：{buf[-500:]}")
            time.sleep(0.02)
    raise TimeoutError(f"标记「{marker}」未在 {timeout}s 内出现，stdout 尾部：{buf[-500:]}")


def cli_env(home: Path, **extra: str) -> dict[str, str]:
    """子进程环境：隔离 HOME + fake 注入。"""
    env = {
        **os.environ,
        "HOME": str(home),
        "USERPROFILE": str(home),
        "DELTA_FAKE_PROVIDER": "scripted",
    }
    env.update(extra)
    return env


def query_db(db: Path, sql: str, params: tuple = ()) -> list[tuple]:
    """只读查询业务库（父进程视角）。"""
    conn = sqlite3.connect(str(db))
    try:
        return list(conn.execute(sql, params))
    finally:
        conn.close()


def latest_session_id(agent_db: Path) -> str:
    """取业务库中最近更新的会话 id（隔离 HOME 下唯一）。"""
    rows = query_db(
        agent_db, "SELECT id FROM sessions ORDER BY updated_at DESC LIMIT 1"
    )
    assert rows, "业务库中无会话"
    return str(rows[0][0])


def test_sigkill_at_confirm_then_resume_executes_once(
    tmp_path: Path, home: Path
) -> None:
    """场景 A：确认卡等待中 SIGKILL → 新进程 resume → 副作用恰执行 1 次。"""
    agent_db = home / ".delta-lg" / "agent.db"
    target = tmp_path / "e2e-resume.txt"
    env = cli_env(
        home,
        DELTA_FAKE_TOOL="write_file",
        DELTA_FAKE_TOOL_ARGS='{"path":"' + str(target) + '","content":"v1"}',
    )

    # ── 进程 1：REPL 输入任务 → 运行至确认卡 → SIGKILL ─────────────────────
    proc1 = spawn_repl(
        tmp_path,
        home,
        {
            "DELTA_FAKE_TOOL": "write_file",
            "DELTA_FAKE_TOOL_ARGS": '{"path":"' + str(target) + '","content":"v1"}',
        },
    )
    try:
        wait_for_marker(proc1, REPL_MARKER)
        assert proc1.stdin is not None
        proc1.stdin.write("写文件\n")
        proc1.stdin.flush()
        wait_for_marker(proc1, CONFIRM_MARKER)
    finally:
        proc1.send_signal(signal.SIGKILL)
        proc1.wait(timeout=30)
    assert not target.exists()  # 等待确认中：尚未执行

    session_id = latest_session_id(agent_db)

    # 检查点已持久化：业务库可见该会话（跨进程恢复的前提）
    assert query_db(agent_db, "SELECT 1 FROM sessions WHERE id = ?", (session_id,))

    # ── 进程 2：resume 重现确认卡 → 应答 a → 完成 ───────────────────────────
    proc2 = subprocess.run(
        _CMD + ["resume", session_id],
        cwd=str(tmp_path),
        env=env,
        input="a\n",
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc2.returncode == 0, proc2.stdout + proc2.stderr
    assert "确认请求" in proc2.stdout  # resume 先重现 confirm_request

    # 副作用恰执行 1 次：目标文件内容正确且 tool 落库行唯一
    assert target.read_text(encoding="utf-8") == "v1"
    tool_rows = query_db(
        agent_db,
        "SELECT COUNT(*) FROM messages WHERE session_id = ? AND role = 'tool'",
        (session_id,),
    )
    assert tool_rows[0][0] == 1


def test_tools_side_effect_replayed_not_rerun_across_restart(
    tmp_path: Path, idempotency_harness: Any
) -> None:
    """场景 B（kill 点③严格口径）：tools 已落库 → 新实例回放，副作用 0。

    实例 1（sqlite 检查点）预置 plan/in_flight/tool_results → 关闭；
    实例 2（新服务 + 同一检查点文件）drive_pending → ResultStore 回放。
    """

    async def scenario() -> tuple[int, str]:
        ckpt = tmp_path / "checkpoints.db"
        target = tmp_path / "e2e-replay.txt"
        target.write_text("original", encoding="utf-8")
        harness1 = await idempotency_harness.create(
            tmp_path,
            permission={"mode": "yolo", "yolo_armed": True, "allowlist": []},
            checkpointer_kind="sqlite",
            checkpoint_path=ckpt,
        )
        try:
            await harness1.ensure_session("sess-replay")
            await harness1.preset_tool_state(
                "sess-replay",
                call_id="c1",
                tool="write_file",
                args={"path": str(target), "content": "MUST-NOT-WRITE"},
                output="replayed",
            )
        finally:
            await harness1.close()  # 关闭实例 1（连接与检查点持久化）

        # 实例 2：全新服务 + 同一检查点文件（≈新进程）
        harness2 = await idempotency_harness.create(
            tmp_path,
            permission={"mode": "yolo", "yolo_armed": True, "allowlist": []},
            checkpointer_kind="sqlite",
            checkpoint_path=ckpt,
        )
        try:
            pending = await harness2.runner.resume_pending("sess-replay")
            assert pending is not None  # 跨实例可见未决运行
            await harness2.drive_pending("sess-replay")
            return (
                harness2.side_effects,
                target.read_text(encoding="utf-8"),
            )
        finally:
            await harness2.close()

    side_effects, content = asyncio.run(scenario())
    assert side_effects == 0  # 已落库 tool_call_id 回放，不重跑
    assert content == "original"  # 文件内容不变


def test_pending_run_exposed_across_restart(
    tmp_path: Path, home: Path
) -> None:
    """resume_pending / PendingRun 跨进程暴露：SIGKILL 后新进程可读 next/requests。"""
    from delta_agent_langgraph_cli.runtime import RunOptions, create_service

    agent_db = home / ".delta-lg" / "agent.db"
    proc = spawn_repl(
        tmp_path,
        home,
        {
            "DELTA_FAKE_TOOL": "write_file",
            "DELTA_FAKE_TOOL_ARGS": '{"path":"'
            + str(tmp_path / "pending.txt")
            + '","content":"v"}',
        },
    )
    try:
        wait_for_marker(proc, REPL_MARKER)
        assert proc.stdin is not None
        proc.stdin.write("写文件\n")
        proc.stdin.flush()
        wait_for_marker(proc, CONFIRM_MARKER)
    finally:
        proc.send_signal(signal.SIGKILL)
        proc.wait(timeout=30)

    session_id = latest_session_id(agent_db)

    async def read_pending() -> tuple[tuple[str, ...], int]:
        service, _registry, _runtime = await create_service(
            RunOptions(provider="scripted", project_root=tmp_path, db_path=agent_db)
        )
        try:
            pending = await service.resume_pending(session_id)
            assert pending is not None
            assert pending.requests, "resume_pending 未重现 confirm_request"
            snapshot = await service.runner.snapshot(session_id)
            assert snapshot.next  # aget_state 可读 next（US-L04）
            assert snapshot.values.get("messages")  # aget_state 可读 messages
            return pending.next_nodes, len(pending.requests)
        finally:
            await service.close()

    next_nodes, request_count = asyncio.run(read_pending())
    assert next_nodes == ("confirm",)
    assert request_count == 1
