"""llm 节点：system 组装 + 工作集投影 + 流式 + 自愈重试 + usage（§2.3/N8/D-1）。

本模块的「模型调用」指的是唯一的扣费点（model.bind_tools(...).astream），
不是压缩摘要（自研确定性，无 LLM 调用）。

D-1 幂等：进入时若 in_flight.llm_settled=True（用量已落库）则跳过重调，
避免断点恢复重复扣费；调用前写 llm_call_id，结算后置 llm_settled。
N8 自愈：可重试错误且本轮未流出内容帧且 heals <= heal_retries 时，注入旧版同款
HumanMessage 重试；已流出内容帧或不可重试则原样终止（避免已渲染文本重复）。
"""

from __future__ import annotations

import platform
import uuid
from datetime import date
from typing import Any, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, SystemMessage
from langchain_core.runnables import RunnableConfig

from delta_agent_langgraph_shared import ProviderError, Usage

from ...context import ContextCompressor
from ...llm.chunks import ChunkReader
from ...prompts import (
    OverrideResolver,
    PromptAssembler,
    PromptContext,
    load_project_overrides,
)
from ...tools.registry import ToolRegistry
from ..emit import emit_usage
from ..state import AgentState, RunLimits, error_payload

__all__ = ["llm_node", "make_llm_node"]


def _content_streamed(chunk: AIMessageChunk) -> bool:
    """本 chunk 是否含已渲染内容帧（文本/reasoning/工具调用头）。"""
    if isinstance(chunk.content, str) and chunk.content:
        return True
    if ChunkReader.reasoning_blocks(chunk):
        return True
    return bool(chunk.tool_call_chunks)


def _to_ai_message(chunk: AIMessageChunk) -> AIMessage:
    """累加后的 chunk → 可入 state 的 AIMessage（tool_calls 已解析）。"""
    return AIMessage(
        content=chunk.content,
        tool_calls=chunk.tool_calls,
        id=chunk.id,
        usage_metadata=chunk.usage_metadata,
    )


async def llm_node(
    state: AgentState,
    *,
    model: BaseChatModel,
    registry: ToolRegistry,
    limits: RunLimits,
    assembler: PromptAssembler,
    compressor: ContextCompressor,
    # langgraph 节点 config 注入要求字面注解 "Optional[RunnableConfig]"（PEP 604 不识别）
    config: Optional[RunnableConfig] = None,  # noqa: UP045
    memory_factory: Any | None = None,
    skill_factory: Any | None = None,
    project_id_provider: Any | None = None,
) -> dict[str, Any]:
    """执行一轮模型流式调用（含投影、重试、usage 入账）。

    Args:
        state: 当前图状态。
        model: ChatModel（FakeChatModel 或真实 Provider）。
        registry: 工具注册表（提供 definitions + StructuredTool）。
        limits: 运行限制（闭包注入）。
        assembler: 提示词组装器。
        compressor: 上下文压缩器（提供 token 口径与摘要前缀判定）。
        config: LangGraph 注入的运行配置（可读取 configurable.session_id；M4）。
        memory_factory: 按 session_id 解析 MemoryStore（M4；缺省 None 不注入）。
        skill_factory: 按 session_id 解析 SkillState（M4；缺省 None 不注入）。
        project_id_provider: 按 session_id 解析项目 id（记忆 scope）。

    Returns:
        需写入 state 的通道增量。
    """
    in_flight = dict(state.get("in_flight", {}))
    if in_flight.get("llm_settled"):
        # D-1：本次调用已结算，恢复时跳过重调（消息已在检查点中）。
        return {}

    call_id = str(uuid.uuid4())
    in_flight["llm_call_id"] = call_id
    in_flight["llm_settled"] = False

    turn = int(state.get("turn", 0))
    budget = dict(state.get("budget", {}))
    heals = int(state.get("heals", 0))
    tool_specs = registry.definitions()
    # T08：项目级 agent.md 覆盖 L3 Project 层（Identity locked 由 resolver/组装侧双防）
    project_texts = load_project_overrides(limits.project_root)
    overrides = (
        OverrideResolver().resolve(project=project_texts) if project_texts else None
    )

    # M4（T10-2）：session 上下文解析（configurable.session_id 由 runner.config 注入）。
    session_id = str(
        (config or {}).get("configurable", {}).get("session_id") or limits.session_id
    )

    # M4：Skills 双阶段注入（清单每轮；已加载全文每轮）。
    skill_listings: list[str] = []
    loaded_skills: list[str] = []
    if skill_factory is not None:
        skill_state = skill_factory(session_id)
        if skill_state is not None:
            skill_listings = list(skill_state.listings())
            loaded_skills = list(skill_state.loaded_texts())

    memory_entries: list[str] = []
    if memory_factory is not None and turn == 1:
        # 记忆召回仅 turn==1 执行（对齐旧版「run 前召回一次」）；query = 工作集最新 user 消息。
        memory_store = memory_factory(session_id)
        if memory_store is not None:
            query = _latest_user_text(state)
            if query:
                project_id = (
                    project_id_provider(session_id)
                    if project_id_provider is not None
                    else limits.project_id
                )
                entries = await memory_store.recall(
                    query, project_id=project_id or None, limit=5
                )
                memory_entries = [f"[{entry.layer}] {entry.content}" for entry in entries]

    system = assembler.assemble(
        PromptContext(
            mode="react",
            cwd=str(limits.project_root),
            platform=platform.system(),
            today=date.today().isoformat(),
            project_root=str(limits.project_root),
            tool_specs=tool_specs,
            todos=list(state.get("todos", [])),
            skill_listings=skill_listings,
            loaded_skills=loaded_skills,
            memory_entries=memory_entries,
        ),
        overrides,
    ).text

    # §2.9 工作集投影：原始 messages 通道不删，只按 summary_upto 读后缀。
    from langchain_core.messages import HumanMessage as _HM

    working_raw = list(state.get("messages", []))
    upto = int(state.get("summary_upto", 0))
    msgs: list[Any] = [SystemMessage(content=system)]
    if state.get("summary"):
        msgs.append(_HM(content=state["summary"]))
    msgs.extend(working_raw[upto:])

    lc_tools = registry.to_langchain_tools()
    bound = model.bind_tools(lc_tools)
    chunks: list[AIMessageChunk] = []
    streamed = False
    delta_in = 0
    delta_out = 0
    fatal: ProviderError | None = None

    while True:
        try:
            chunks = []
            streamed = False
            delta_in = 0
            delta_out = 0
            fatal = None
            async for chunk in bound.astream(msgs):
                if not isinstance(chunk, AIMessageChunk):
                    continue
                if _content_streamed(chunk):
                    streamed = True
                usage = ChunkReader.usage(chunk)
                if usage is not None:
                    delta_in += usage.input_tokens
                    delta_out += usage.output_tokens
                chunks.append(chunk)
            break
        except ProviderError as exc:
            fatal = exc
            retriable = bool(getattr(exc, "retriable", False))
            if retriable and not streamed and heals < limits.heal_retries:
                heals += 1
                message = str(getattr(exc, "message", "") or "unknown")
                msgs.append(
                    _HM(
                        content=(
                            f"[系统] 上游流式调用失败（{message}），"
                            "已自动重试，请继续原任务。"
                        )
                    )
                )
                continue
            break

    budget["input_tokens"] = int(budget.get("input_tokens", 0)) + delta_in
    budget["output_tokens"] = int(budget.get("output_tokens", 0)) + delta_out
    usage_summary = Usage(input_tokens=delta_in, output_tokens=delta_out)
    emit_usage(turn, usage_summary)

    if fatal is not None:
        retriable = bool(getattr(fatal, "retriable", False))
        return {
            "budget": budget,
            "heals": heals,
            "stop_reason": "provider_error",
            "stop_note": "上游调用失败，终止",
            "stop_error": error_payload(
                str(getattr(fatal, "message", "") or "provider error"),
                retriable=retriable,
            ),
            "in_flight": in_flight,
        }

    merged = ChunkReader.accumulate(chunks)
    in_flight["llm_settled"] = True
    in_flight["tool_call_ids"] = []
    return {
        "messages": [_to_ai_message(merged)],
        "budget": budget,
        "heals": heals,
        "in_flight": in_flight,
    }


def _latest_user_text(state: AgentState) -> str:
    """取工作集投影中最新一条 user 消息文本（M4 记忆召回 query 口径）。"""
    from langchain_core.messages import HumanMessage as _HM

    upto = int(state.get("summary_upto", 0))
    for message in reversed(list(state.get("messages", []))[upto:]):
        if isinstance(message, _HM):
            content = message.content
            return content if isinstance(content, str) else str(content)
    return ""


def make_llm_node(
    model: BaseChatModel,
    registry: ToolRegistry,
    limits: RunLimits,
    assembler: PromptAssembler,
    compressor: ContextCompressor,
    *,
    memory_factory: Any | None = None,
    skill_factory: Any | None = None,
    project_id_provider: Any | None = None,
):
    """把运行时依赖绑定到 llm_node（供 builder 注册）。"""
    from functools import partial

    return partial(
        llm_node,
        model=model,
        registry=registry,
        limits=limits,
        assembler=assembler,
        compressor=compressor,
        memory_factory=memory_factory,
        skill_factory=skill_factory,
        project_id_provider=project_id_provider,
    )
