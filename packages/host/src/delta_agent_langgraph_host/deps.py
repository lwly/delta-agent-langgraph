"""HostDeps：host 服务装配（Provider 解析链 / registry / MCP / hub / runtime）。

本模块的「装配」指的是把 serve 参数与环境变量解析为 core 运行对象并挂接
hub 编排中枢，不是 CLI REPL 装配（cli/runtime.py 单会话口径）也不是路由本身。

依赖方向（B3-12 修订）：cli → host → core → shared；本模块是 Provider 解析链
的 host 侧唯一装配点（口径与 cli/runtime.py 同源：resolver 四级链 + Fake 注入）。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from delta_agent_langgraph_core.context import ContextCompressor
from delta_agent_langgraph_core.graph import RunLimits
from delta_agent_langgraph_core.mcp import McpServerConfig, McpToolHost, load_mcp_config
from delta_agent_langgraph_core.prompts import PromptAssembler
from delta_agent_langgraph_core.providers.resolver import resolve_model
from delta_agent_langgraph_core.runtime import make_checkpointer
from delta_agent_langgraph_core.runtime.session_runtime import SessionRuntime
from delta_agent_langgraph_core.session import AgentService
from delta_agent_langgraph_core.tools.registry import ToolRegistry

from .hub import SessionHub

__all__ = ["HostDeps", "build_deps"]

logger = logging.getLogger("delta_agent_langgraph_host")

_PERMISSION_MODES = frozenset({"plan", "default", "yolo"})


@dataclass
class HostDeps:
    """host 单例依赖集（app.state.deps 持有；lifespan 收尾关闭）。"""

    service: AgentService
    hub: SessionHub
    runtime: SessionRuntime
    registry: ToolRegistry
    web_dist_dir: Path | None = None
    resources: list[Any] = field(default_factory=list)

    async def close(self) -> None:
        """优雅收尾：MCP 宿主 / 检查点 / 业务库连接（service.close 统一口径）。"""
        for resource in self.resources:
            closer = getattr(resource, "aclose", None)
            if closer is not None:
                try:
                    await closer()
                except Exception:  # noqa: BLE001 - 收尾资源逐个容忍失败
                    logger.warning("host 资源关闭失败", exc_info=True)
        await self.service.close()


def _normalize_permission(mode: str) -> str:
    return mode if mode in _PERMISSION_MODES else "default"


async def build_deps(
    *,
    provider: str = "",
    model: str = "",
    permission: str = "default",
    max_cost: float = 5.0,
    max_turns: int = 50,
    project_root: Path | None = None,
    db_path: Path | None = None,
    checkpoint_kind: str = "sqlite",
    web_dist_dir: Path | None = None,
    ask_timeout_s: float | None = None,
    mcp_enabled: bool = True,
) -> HostDeps:
    """装配 HostDeps（镜像 cli/runtime.create_service 口径 + hub 编排挂接）。

    ask_user 经 ``ask_user_factory``（按 session_id 解析 hub responder）注入——
    host 是多会话进程，responder 必须携带会话上下文。
    """
    from delta_agent_langgraph_shared import ConfigDirs

    root = project_root or Path.cwd()
    registry = ToolRegistry()
    registry.register_builtins()
    limits = RunLimits(
        max_turns=max_turns,
        cost_budget=max_cost,
        session_id="host",
        project_id="host",
        project_root=root,
        model_name=model,
    )
    model_obj = resolve_model(explicit_id=provider) if provider else resolve_model()

    mcp_host: McpToolHost | None = None
    if mcp_enabled:
        mcp_host = _load_mcp_host_degradable(registry, root)

    hub_holder: dict[str, SessionHub] = {}
    runtime_holder: dict[str, SessionRuntime] = {}

    def ask_user_factory(session_id: str) -> Any:
        hub = hub_holder.get("hub")
        return hub.ask_responder_for(session_id) if hub is not None else None

    def memory_factory(session_id: str) -> Any:
        runtime = runtime_holder.get("runtime")
        return runtime.memory(session_id) if runtime is not None else None

    def skill_factory(session_id: str) -> Any:
        runtime = runtime_holder.get("runtime")
        # root 由 SessionRuntime 缓存回落（register_session 预热，hub.send 前调用）
        return runtime.skill_state(session_id) if runtime is not None else None

    def project_id_provider(session_id: str) -> str:
        runtime = runtime_holder.get("runtime")
        return runtime.project_id_for(session_id) if runtime is not None else ""

    try:
        service = await AgentService.create(
            model=model_obj,
            registry=registry,
            limits=limits,
            assembler=PromptAssembler(),
            compressor=ContextCompressor(
                window_tokens=limits.window_tokens,
                trigger_pct=limits.trigger_pct,
                target_pct=limits.target_pct,
                keep_recent_turns=limits.keep_recent_turns,
            ),
            checkpointer=await make_checkpointer(checkpoint_kind),  # type: ignore[arg-type]
            permission={
                "mode": _normalize_permission(permission),  # type: ignore[typeddict-item]
                "yolo_armed": _normalize_permission(permission) == "yolo",
                "allowlist": [],
            },
            model_name=model,
            ask_user_factory=ask_user_factory,
            memory_factory=memory_factory,
            skill_factory=skill_factory,
            project_id_provider=project_id_provider,
            db_path=db_path or ConfigDirs.db_path(),
            mcp_host=mcp_host,
        )
    except BaseException:
        if mcp_host is not None:
            await mcp_host.aclose()
        raise

    runtime = SessionRuntime(service.store)
    runtime_holder["runtime"] = runtime
    hub = SessionHub(service, runtime, ask_timeout_s=ask_timeout_s)
    hub_holder["hub"] = hub
    resources: list[Any] = []
    if mcp_host is not None:
        resources.append(mcp_host)
    return HostDeps(
        service=service,
        hub=hub,
        runtime=runtime,
        registry=registry,
        web_dist_dir=web_dist_dir,
        resources=resources,
    )


def _load_mcp_host_degradable(
    registry: ToolRegistry, root: Path
) -> McpToolHost | None:
    """读 mcp.json 并挂载 MCP 宿主；配置损坏降级为无 MCP（与 cli 同口径）。"""
    configs: dict[str, McpServerConfig] = {}
    try:
        configs = load_mcp_config(str(root))
    except Exception as exc:  # noqa: BLE001 - 配置损坏不阻塞启动
        logger.warning("mcp 配置加载失败，已降级为无 MCP： %s", exc)
    if not configs:
        return None
    return McpToolHost(registry, configs)
