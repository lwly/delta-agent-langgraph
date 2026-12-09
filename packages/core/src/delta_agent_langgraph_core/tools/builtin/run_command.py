"""run_command：项目内 shell 命令执行（danger: confirm，全局并发 2）。

本模块的「命令」指的是 LLM 请求的 shell 字符串；复合命令由权限网关判 confirm，
真正执行时经 ``/bin/sh -c`` 在沙箱根目录运行，超时/abort 进程组强杀。
"""

from __future__ import annotations

import asyncio
import os
import signal
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from delta_agent_langgraph_shared import SandboxError, ToolResult

from ..base import AgentTool, ToolContext, fail, ok
from ..sandbox import SANDBOX
from .common import coerce_bool, coerce_int

DEFAULT_CMD_TIMEOUT_MS = 120_000
MAX_TIMEOUT_MS = 600_000
MAX_CMD_OUTPUT = 10_000
MAX_STDERR_CHARS = 4_000


@dataclass
class ShellOutcome:
    """命令执行结果（进程组收尾后的原始输出）。"""

    code: int | None
    stdout: str
    stderr: str
    timed_out: bool = False
    aborted: bool = False


def trim_output(outcome: ShellOutcome) -> str:
    """输出截断与退出码尾巴（对齐旧版 trimOutput 口径）。"""
    parts: list[str] = []
    stdout = outcome.stdout
    if len(stdout) > MAX_CMD_OUTPUT:
        stdout = stdout[:MAX_CMD_OUTPUT] + "\n...[stdout truncated]"
    if stdout:
        parts.append(stdout)
    if outcome.stderr:
        stderr = (
            outcome.stderr[:MAX_STDERR_CHARS] + "\n...[stderr truncated]"
            if len(outcome.stderr) > MAX_STDERR_CHARS
            else outcome.stderr
        )
        parts.append(stderr)
    tail = "\n[command timed out]" if outcome.timed_out else f"\n[exit code: {outcome.code}]"
    return "\n".join(parts) + tail


def _kill_group(proc: asyncio.subprocess.Process) -> None:
    """进程组强杀，避免孙进程持有管道。"""
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except ProcessLookupError:
            pass


async def run_shell(
    command: str, cwd: str, timeout_ms: int, abort: asyncio.Event
) -> ShellOutcome:
    """执行命令；超时或 abort 时收集已有输出并返回。"""
    try:
        proc = await asyncio.create_subprocess_shell(
            command,
            cwd=cwd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
    except OSError as exc:
        return ShellOutcome(code=None, stdout="", stderr=str(exc))
    comm = asyncio.ensure_future(proc.communicate())
    abort_wait = asyncio.ensure_future(abort.wait())
    done, _ = await asyncio.wait(
        {comm, abort_wait}, timeout=timeout_ms / 1000, return_when=asyncio.FIRST_COMPLETED
    )
    if comm in done:
        abort_wait.cancel()
        stdout, stderr = comm.result()
        return ShellOutcome(
            code=proc.returncode,
            stdout=stdout.decode("utf-8", "replace"),
            stderr=stderr.decode("utf-8", "replace"),
        )

    _kill_group(proc)
    aborted = abort_wait in done and abort.is_set()
    abort_wait.cancel()
    try:
        stdout, stderr = await asyncio.wait_for(comm, timeout=5.0)
    except TimeoutError:
        comm.cancel()
        stdout, stderr = b"", b""
    return ShellOutcome(
        code=proc.returncode if not aborted else None,
        stdout=stdout.decode("utf-8", "replace"),
        stderr=stderr.decode("utf-8", "replace"),
        timed_out=not aborted,
        aborted=aborted,
    )


class RunCommandTool(AgentTool):
    """在沙箱根目录执行 shell 命令。"""

    name = "run_command"
    description = "在项目目录中执行 shell 命令。高危工具：默认需要用户确认。"
    schema = {
        "type": "object",
        "properties": {
            "command": {"type": "string"},
            "cwd": {
                "type": "string",
                "description": "relative directory to run in (default project root)",
            },
            "timeout": {
                "type": "number",
                "description": "timeout in ms (default 120000, max 600000)",
            },
            "run_in_background": {
                "type": "boolean",
                "description": (
                    "run in background (F-54): returns a bg_* handle immediately;"
                    " poll output with task_output"
                ),
            },
            "description": {
                "type": "string",
                "description": "short description of the command (background mode)",
            },
        },
        "required": ["command"],
    }
    danger = "confirm"

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        """执行命令并返回带退出码尾部的输出。"""
        command = str(args.get("command", ""))
        if not command.strip():
            return fail("command is empty")
        if coerce_bool(args.get("run_in_background")):
            # schema 保留旧版字段以对齐契约；后台任务属 P1（F-54），本版不实现。
            return fail("run_in_background is not available in M1-M2")
        try:
            cwd = SANDBOX.assert_inside(
                Path(ctx.project_root), Path(str(args.get("cwd", ".")))
            )
        except SandboxError as exc:
            return fail(str(exc))
        timeout = min(
            MAX_TIMEOUT_MS,
            coerce_int(args.get("timeout"), ctx.default_timeout_ms or DEFAULT_CMD_TIMEOUT_MS),
        )
        outcome = await run_shell(command, str(cwd), timeout, ctx.abort)
        if outcome.aborted:
            return fail("命令已被中止（abort 信号）", "aborted")
        text = trim_output(outcome)
        succeeded = outcome.code == 0 and not outcome.timed_out
        return ok(text) if succeeded else fail(text)
