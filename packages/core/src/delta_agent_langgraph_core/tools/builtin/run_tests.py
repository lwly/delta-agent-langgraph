"""run_tests：探测并运行项目测试套件（npm/pytest/cargo/go）。

本模块的「测试」指的是探测项目配置文件后执行测试命令，不是测试框架本身的实现。

ok 判定保持旧版口径 ``code == 0``（与 run_command 不同，勿统一）；filter 一律
经 shlex.quote 包裹，防 LLM 产出参数注入 shell。
"""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any

from delta_agent_langgraph_shared import SandboxError, ToolResult

from ..base import AgentTool, ToolContext, fail, ok
from ..sandbox import SANDBOX
from .run_command import DEFAULT_CMD_TIMEOUT_MS, run_shell, trim_output


class RunTestsTool(AgentTool):
    """探测测试框架并执行测试。"""

    name = "run_tests"
    description = "探测并运行项目测试套件（npm/vitest/jest/pytest/cargo/go）。"
    schema = {
        "type": "object",
        "properties": {
            "filter": {"type": "string", "description": "optional test name/file filter"},
        },
    }
    danger = "confirm"

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        """按项目配置文件选择测试命令。"""
        test_filter = str(args.get("filter", "")).strip()
        quoted = shlex.quote(test_filter) if test_filter else ""
        try:
            root = SANDBOX.assert_inside(Path(ctx.project_root), Path("."))
        except SandboxError as exc:
            return fail(str(exc))

        package_json = root / "package.json"
        if package_json.is_file():
            try:
                package = json.loads(package_json.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                package = {}
            scripts = package.get("scripts") or {}
            if scripts.get("test"):
                manager = (
                    "pnpm"
                    if str(package.get("packageManager") or "").startswith("pnpm")
                    else "npm"
                )
                command = f"{manager} test -- {quoted}" if test_filter else f"{manager} test"
                return await self._run(command, root, ctx)

        if (root / "pytest.ini").is_file():
            command = f"python3 -m pytest {quoted}" if test_filter else "python3 -m pytest"
            return await self._run(command, root, ctx)
        if (root / "Cargo.toml").is_file():
            command = f"cargo test {quoted}" if test_filter else "cargo test"
            return await self._run(command, root, ctx)
        return fail(
            "no test runner detected (looked for package.json test script, pytest.ini, Cargo.toml)"
        )

    async def _run(self, command: str, root: Path, ctx: ToolContext) -> ToolResult:
        """执行测试命令（历史口径：只看退出码）。"""
        outcome = await run_shell(command, str(root), DEFAULT_CMD_TIMEOUT_MS, ctx.abort)
        text = trim_output(outcome)
        return ok(text) if outcome.code == 0 else fail(text)
