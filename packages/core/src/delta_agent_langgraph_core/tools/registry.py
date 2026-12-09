"""ToolRegistry：登记 + TaskGroup 并行执行 + LangChain 工具适配（§2.7）。

本模块的「并行」指的是同一轮多个 tool_call 的并发调度（写按 resolve 后绝对路径
互斥、命令并发上限 2、结果按输入顺序），不是 LangGraph 并行节点，也不是多线程。

不使用框架 ToolNode：其异常策略会中断整轮且无按文件互斥/并发上限注入口（R4）。
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any

from langchain_core.tools import StructuredTool

from delta_agent_langgraph_shared import DeltaError, SandboxError, ToolResult, ToolSpec

from .base import AgentTool, ToolContext, ToolPlan
from .sandbox import SANDBOX

CMD_CONCURRENCY = 2
_WRITE_MUTEX_TOOLS = frozenset({"write_file", "edit_file"})
logger = logging.getLogger("delta_agent_langgraph_core.tools")


class ToolRegistry:
    """工具注册表 + 统一执行入口（会话级实例持有锁表与信号量）。"""

    def __init__(self) -> None:
        self._tools: dict[str, AgentTool] = {}
        self._file_locks: dict[str, asyncio.Lock] = {}
        self._cmd_sem = asyncio.Semaphore(CMD_CONCURRENCY)

    def register(self, tool: AgentTool) -> None:
        """登记工具；重名视为配置错误。"""
        if tool.name in self._tools:
            raise DeltaError(f"tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def register_builtins(self) -> None:
        """登记 MVP 11 个内置工具。"""
        from .builtin import register_builtins as _register_builtins

        _register_builtins(self)

    def get(self, name: str) -> AgentTool | None:
        """按名取工具；未登记返回 None。"""
        return self._tools.get(name)

    def names(self) -> list[str]:
        """已登记工具名（登记顺序）。"""
        return list(self._tools)

    def definitions(self) -> list[ToolSpec]:
        """工具声明清单（供模型 tools 参数序列化）。"""
        return [
            ToolSpec(name=tool.name, description=tool.description, parameters=tool.schema)
            for tool in self._tools.values()
        ]

    def to_langchain_tools(self, ctx: ToolContext | None = None) -> list[StructuredTool]:
        """把工具适配为 StructuredTool（可被 ChatModel.bind_tools 消费）。

        Args:
            ctx: 执行上下文；缺省构造最小上下文（仅供 schema 检查，不执行工具）。
        """
        effective = ctx or ToolContext(
            session_id="langchain", project_id="langchain", project_root=Path(".")
        )
        tools: list[StructuredTool] = []
        for tool in self._tools.values():
            def stub(**_: Any) -> str:
                return ""

            async def invoke(_tool: AgentTool = tool, **kwargs: Any) -> str:
                result = await _tool.execute(kwargs, effective)
                return result.output

            tools.append(
                StructuredTool.from_function(
                    func=stub,
                    coroutine=invoke,
                    name=tool.name,
                    description=tool.description,
                    args_schema=tool.schema,  # type: ignore[arg-type]
                )
            )
        return tools

    async def execute_batch(
        self, plans: list[ToolPlan], ctx: ToolContext
    ) -> list[ToolResult]:
        """按输入顺序并行执行计划；单工具异常封装为 ok=False 不上抛。"""
        results: list[ToolResult | None] = [None] * len(plans)

        async def run_one(index: int, plan: ToolPlan) -> None:
            results[index] = await self._execute_one(plan, ctx)

        async with asyncio.TaskGroup() as group:
            for index, plan in enumerate(plans):
                if plan["action"] == "execute":
                    group.create_task(run_one(index, plan))

        output: list[ToolResult] = []
        for result, plan in zip(results, plans, strict=True):
            if result is not None:
                output.append(result)
                continue
            if plan["action"] == "resolved" and plan["resolved"]:
                output.append(ToolResult.model_validate(plan["resolved"]))
            else:
                output.append(
                    ToolResult(
                        call_id=plan["call_id"],
                        ok=False,
                        output=f"tool {plan['name']} missing result",
                        error="internal_error",
                    )
                )
        return output

    async def _execute_one(self, plan: ToolPlan, ctx: ToolContext) -> ToolResult:
        """单工具执行包装：全量捕获异常，错误码沿用 DeltaError.code。"""
        try:
            return await self._execute_one_inner(plan, ctx)
        except Exception as exc:  # noqa: BLE001 - 自愈约定，绝不中断兄弟任务
            error_code = exc.code if isinstance(exc, DeltaError) else str(exc)
            return ToolResult(
                call_id=plan["call_id"],
                ok=False,
                output=f"tool {plan['name']} crashed: {exc}",
                error=error_code,
            )

    async def _execute_one_inner(self, plan: ToolPlan, ctx: ToolContext) -> ToolResult:
        tool = self._tools.get(plan["name"])
        if tool is None:
            return ToolResult(
                call_id=plan["call_id"],
                ok=False,
                output=f"unknown tool: {plan['name']}. Available: {', '.join(self.names())}",
                error="unknown_tool",
            )
        args = plan["args"]
        if args is None:
            raw = (plan["arguments"] or "").strip()
            if not raw:
                args = {}
            else:
                try:
                    parsed = json.loads(raw)
                except json.JSONDecodeError:
                    return ToolResult(
                        call_id=plan["call_id"],
                        ok=False,
                        output=(
                            f"invalid arguments for {plan['name']}: "
                            "arguments is not valid JSON object"
                        ),
                        error="invalid_args",
                    )
                args = parsed if isinstance(parsed, dict) else None
            if args is None:
                return ToolResult(
                    call_id=plan["call_id"],
                    ok=False,
                    output=(
                        f"invalid arguments for {plan['name']}: "
                        "arguments is not valid JSON object"
                    ),
                    error="invalid_args",
                )
        missing = [key for key in tool.schema.get("required", []) if key not in args]
        if missing:
            return ToolResult(
                call_id=plan["call_id"],
                ok=False,
                output=(
                    f"invalid arguments for {plan['name']}: "
                    f"missing required: {', '.join(missing)}"
                ),
                error="invalid_args",
            )

        result = await self._dispatch(plan["name"], tool, args, ctx)
        result.call_id = plan["call_id"]
        return result

    async def _dispatch(
        self, name: str, tool: AgentTool, args: dict[str, Any], ctx: ToolContext
    ) -> ToolResult:
        if name == "run_command":
            async with self._cmd_sem:
                return await tool.execute(args, ctx)
        if name in _WRITE_MUTEX_TOOLS:
            async with self._lock_for(args, ctx):
                return await tool.execute(args, ctx)
        return await tool.execute(args, ctx)

    def _lock_for(self, args: dict[str, Any], ctx: ToolContext) -> asyncio.Lock:
        """锁键取 resolve 后绝对路径（防 ./a/../b 别名绕过）。"""
        raw = str(args.get("path", ""))
        try:
            key = str(SANDBOX.assert_inside(Path(ctx.project_root), Path(raw)))
        except SandboxError:
            key = raw
        lock = self._file_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._file_locks[key] = lock
        return lock


__all__ = ["CMD_CONCURRENCY", "ToolRegistry"]
