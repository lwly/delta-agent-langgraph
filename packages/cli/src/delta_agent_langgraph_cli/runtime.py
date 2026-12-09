"""RunOptions / 装配链：模型、权限、限制、服务创建（Provider 链装配）。

本模块的「装配」指的是把 CLI 参数与环境变量解析为 core 的运行对象
（AgentService / RunLimits / PermissionState），不是业务逻辑本身。

D-2：权限只作为**空线程首次运行**的初始 state 注入；resume 不设任何覆写入口。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel

from delta_agent_langgraph_core.context import ContextCompressor
from delta_agent_langgraph_core.graph import RunLimits
from delta_agent_langgraph_core.mcp import McpServerConfig, McpToolHost, load_mcp_config
from delta_agent_langgraph_core.prompts import PromptAssembler
from delta_agent_langgraph_core.providers.resolver import resolve_model
from delta_agent_langgraph_core.runtime import make_checkpointer
from delta_agent_langgraph_core.runtime.session_runtime import SessionRuntime
from delta_agent_langgraph_core.session import AgentService
from delta_agent_langgraph_core.tools.permissions import PermissionState
from delta_agent_langgraph_core.tools.registry import ToolRegistry

__all__ = [
    "RunOptions",
    "build_limits",
    "build_model",
    "build_permission",
    "create_service",
    "normalize_mode",
]

_PERMISSION_MODES = frozenset({"plan", "default", "yolo"})

#: --mode kebab → snake 口径映射（EngineMode；sessions.mode 列存 snake）。
_MODE_ALIASES = {
    "react": "react",
    "plan-execute": "plan_execute",
    "multi-agent": "multi_agent",
}


def normalize_mode(mode: str) -> str:
    """--mode kebab/snake 归一；未知值报错（防静默降级 react）。"""
    normalized = _MODE_ALIASES.get(mode.strip(), mode.strip())
    if normalized not in ("react", "plan_execute", "multi_agent"):
        raise ValueError(f"未知执行模式: {mode}（可选 react / plan-execute / multi-agent）")
    return normalized


@dataclass
class RunOptions:
    """一次 CLI 运行的参数集合。"""

    provider: str = ""
    model: str = ""
    permission: str = "default"
    yolo: bool = False
    max_cost: float = 5.0
    max_turns: int = 50
    json_output: bool = False
    # T09：执行模式（snake 口径 EngineMode；kebab 入参经 normalize_mode 转换）
    mode: str = "react"
    project_root: Path = field(default_factory=Path.cwd)
    db_path: Path | None = None
    # T08：检查点存储类型（生产缺省 sqlite，落 ~/.delta-lg/checkpoints.db）
    checkpoint_kind: str = "sqlite"


def build_model(options: RunOptions) -> BaseChatModel:
    """模型解析链（T06）：``--provider`` 显式 id > 四级解析链（resolver）。

    ``--provider`` 只作为 ``resolve_model(explicit_id=...)`` 的 wanted 注入，
    **不直接 factory.build**——否则绕过存储链（存储密钥/模型不可达、env 兜底
    与干净报错失效，vendor preset placeholder 短路导致运行时 401）。
    解析链优先级：DELTA_FAKE_PROVIDER > 显式 id / DELTA_PROVIDER > 各家 Key
    环境变量 > ``~/.delta-lg/models.json`` 存储配置。
    """
    if options.provider:
        return resolve_model(explicit_id=options.provider)
    return resolve_model()


def build_permission(options: RunOptions) -> PermissionState:
    """--permission plan|default|yolo + --yolo 武装（D-2 初始 state 值）。"""
    mode = options.permission if options.permission in _PERMISSION_MODES else "default"
    armed = bool(options.yolo and mode != "plan")
    if options.yolo:
        mode = "yolo"
    return {"mode": mode, "yolo_armed": armed, "allowlist": []}


def build_limits(options: RunOptions) -> RunLimits:
    """把 CLI 参数解析为 RunLimits（闭包注入，不入 state）。"""
    return RunLimits(
        max_turns=options.max_turns,
        cost_budget=options.max_cost,
        session_id="cli",
        project_id="cli",
        project_root=options.project_root,
        model_name=options.model,
    )


async def create_service(
    options: RunOptions, *, ask_user: object | None = None
) -> tuple[AgentService, ToolRegistry, SessionRuntime]:
    """构建 AgentService + 会话运行时（业务库 + 运行器 + 检查点）。

    T07：mcp.json 配置的 MCP 服务器在此接入（常驻会话 + ``mcp__<server>__<tool>``
    桥接）；单服务器连接失败不阻塞启动（仅 logger 告警），配置损坏降级为无 MCP。
    M4：返回第三元 ``SessionRuntime``——调用方在拿到 session_id 后调
    ``await runtime.register_session(session_id)`` 预热（记忆召回 scope /
    Skills 项目级发现的 root 缓存均依赖它）。
    """
    registry = ToolRegistry()
    registry.register_builtins()
    limits = build_limits(options)
    mcp_host = McpToolHost(registry, _load_mcp_configs_degradable(options))
    await mcp_host.attach()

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

    try:
        service = await AgentService.create(
            model=build_model(options),
            registry=registry,
            limits=limits,
            assembler=PromptAssembler(),
            compressor=ContextCompressor(
                window_tokens=limits.window_tokens,
                trigger_pct=limits.trigger_pct,
                target_pct=limits.target_pct,
                keep_recent_turns=limits.keep_recent_turns,
            ),
            checkpointer=await make_checkpointer(options.checkpoint_kind),  # type: ignore[arg-type]
            permission=build_permission(options),
            model_name=options.model,
            ask_user=ask_user,
            memory_factory=memory_factory,
            skill_factory=skill_factory,
            project_id_provider=project_id_provider,
            db_path=options.db_path,
            mcp_host=mcp_host,
        )
    except BaseException:
        await mcp_host.aclose()
        raise
    runtime = SessionRuntime(service.store)
    runtime_holder["runtime"] = runtime
    return service, registry, runtime


def _load_mcp_configs_degradable(options: RunOptions) -> dict[str, McpServerConfig]:
    """读 mcp.json；文件损坏时告警降级为空配置（不阻塞启动）。"""
    import logging

    try:
        return load_mcp_config(str(options.project_root))
    except Exception as exc:  # noqa: BLE001 - 配置损坏不阻塞会话启动
        logging.getLogger("delta_agent_langgraph_cli").warning(
            "mcp 配置加载失败，已降级为无 MCP： %s", exc
        )
        return {}
