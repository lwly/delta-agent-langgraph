"""host 测试共享装配助手（fake 模型 + 内存检查点 + 独立 DB + ASGI 客户端）。"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx

from delta_agent_langgraph_core.context import ContextCompressor
from delta_agent_langgraph_core.graph import RunLimits
from delta_agent_langgraph_core.llm.fake import FakeChatModel
from delta_agent_langgraph_core.prompts import PromptAssembler
from delta_agent_langgraph_core.runtime import make_checkpointer
from delta_agent_langgraph_core.runtime.session_runtime import SessionRuntime
from delta_agent_langgraph_core.session import AgentService
from delta_agent_langgraph_core.tools.registry import ToolRegistry
from delta_agent_langgraph_host.app import create_app
from delta_agent_langgraph_host.deps import HostDeps
from delta_agent_langgraph_host.hub import SessionHub


async def make_service(tmp_path: Path, **kwargs: object) -> AgentService:
    """最小服务（fake 模型 + 内存检查点 + 独立 DB；口径同 unit/session/test_service.py）。"""
    registry = ToolRegistry()
    registry.register_builtins()
    limits = RunLimits(
        max_turns=10, token_budget=100_000, project_root=tmp_path,
        session_id="svc", project_id="svc",
    )
    return await AgentService.create(
        model=FakeChatModel(mode=kwargs.get("mode", "scripted")),  # type: ignore[arg-type]
        registry=registry,
        limits=limits,
        assembler=PromptAssembler(),
        compressor=ContextCompressor(window_tokens=10_000_000),
        checkpointer=await make_checkpointer("memory"),
        db_path=tmp_path / "agent.db",
    )


async def make_deps(
    tmp_path: Path, *, model: Any | None = None, **kwargs: object
) -> HostDeps:
    """HostDeps 直注装配（与 build_deps 同一套工厂接线：memory/skills/project 注入链）。

    Args:
        model: 模型覆写（默认 FakeChatModel scripted；测试可注入记录型模型）。
    """
    runtime_holder: dict[str, SessionRuntime] = {}

    def memory_factory(session_id: str) -> Any:
        runtime = runtime_holder.get("runtime")
        return runtime.memory(session_id) if runtime is not None else None

    def skill_factory(session_id: str) -> Any:
        runtime = runtime_holder.get("runtime")
        return runtime.skill_state(session_id) if runtime is not None else None

    def project_id_provider(session_id: str) -> str:
        runtime = runtime_holder.get("runtime")
        return runtime.project_id_for(session_id) if runtime is not None else ""

    registry = ToolRegistry()
    registry.register_builtins()
    limits = RunLimits(
        max_turns=10, token_budget=100_000, project_root=tmp_path,
        session_id="svc", project_id="svc",
    )
    service = await AgentService.create(
        model=model or FakeChatModel(mode=kwargs.get("mode", "scripted")),  # type: ignore[arg-type]
        registry=registry,
        limits=limits,
        assembler=PromptAssembler(),
        compressor=ContextCompressor(window_tokens=10_000_000),
        checkpointer=await make_checkpointer("memory"),
        memory_factory=memory_factory,
        skill_factory=skill_factory,
        project_id_provider=project_id_provider,
        db_path=tmp_path / "agent.db",
    )
    runtime = SessionRuntime(service.store)
    runtime_holder["runtime"] = runtime
    return HostDeps(
        service=service,
        hub=SessionHub(service, runtime, ask_timeout_s=5.0),
        runtime=runtime,
        registry=registry,
    )


@asynccontextmanager
async def make_client(
    tmp_path: Path, **app_kwargs: Any
) -> AsyncIterator[tuple[httpx.AsyncClient, HostDeps]]:
    """ASGI 内存客户端 + 直注 deps（测试不经过 lifespan）。"""
    deps = await make_deps(tmp_path)
    app = create_app(deps=deps, **app_kwargs)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client, deps
    await deps.close()
