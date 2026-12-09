"""Plan-Execute 模式子图 + 共享编排节点工厂（T09-3）。

本模块的「分层并行」指的是按 DAG 拓扑层 ``Send`` 派发的并行批执行
（层内并行、层间串行），不是旧版进程内 Worker Pool 竞争领取（claim/租约/心跳，
**有意偏离不复刻**，A5-3 已裁决）；「worker」指的是预案形态的 wrapper 节点
（``ainvoke`` 七节点 ReAct 编译子图 + 手动确定性 checkpoint_ns，spike (m) 主案
output 投影证伪后启用），不是独立引擎。

流程（对齐 A4.1）：planner（LLM 拆解，text/thinking 透传，turn=1）→ dispatch
（parse_plan_json，失败回退单节点 → tasks 落库 → topo 环检测）→ Send 派发
worker×N 并行（事件带 agent 标签，node_results 归集）→ collect（层推进/失败
级联取消）→ finish（usage_totals 聚合 → error/text_delta/usage_summary/done
唯一终止序列）。

图布线采用**条件边路由器**（``make_send_router``）：模式级节点（dispatch /
collect / checker）只返回纯 state 更新，由条件边函数决定下一跳——
``stop_reason`` 非空或 ``pending`` 为空 → 终止节点（finish / checker）；
否则按拓扑依赖就绪层返回 ``[Send("worker", ...), ...]``。不使用
``Command(goto=[Send])`` 与静态出边并存的写法（实验证实 goto 与静态边会同
super-step 并发触发，导致 finish 提前执行；见 docs/spike-langgraph-api.md M3 节）。

事件契约（红线 2 / B3-5）：worker 级 ``done``/``usage_summary`` 由桥接层抑制；
整个流以唯一 mode 级 ``done`` 结尾；子图事件 ``agent`` 非空、主图事件恒 None。
"""

from __future__ import annotations

import datetime as _dt
import platform as _platform
import uuid
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.config import get_config
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from delta_agent_langgraph_shared import AgentError, ProviderError, Usage, UsageSummary

from ...llm.chunks import ChunkReader
from ...prompts import PromptAssembler, PromptContext
from ...session.tasks import PlanNode, PlanTaskStore
from ...tools.permissions import PermissionState
from ..emit import emit_kind, emit_usage
from ..state import RunLimits, error_payload, initial_state
from .planning import (
    PLANNER_INSTRUCTION,
    REVIEW_ROUNDS,
    build_plan_items,
    checker_message_text,
    node_prompt,
    topo_layers,
    verdict_of,
)
from .state import ModeState, NodeOutcome, PlanItem, WorkerInput

__all__ = [
    "build_plan_execute_graph",
    "make_checker_node",
    "make_collect_node",
    "make_dispatch_node",
    "make_mode_finish_node",
    "make_orchestrator_node",
    "make_send_router",
    "make_worker_node",
]


# ── 共享小工具 ────────────────────────────────────────────────────────────────


def _system_text(assembler: PromptAssembler, limits: RunLimits, mode: str) -> str:
    """模式级 LLM 调用（planner/编排/检查）的 system 提示词（无工具清单）。"""
    return assembler.assemble(
        PromptContext(
            mode=mode,  # type: ignore[arg-type]
            cwd=str(limits.project_root),
            platform=_platform.system(),
            today=_dt.date.today().isoformat(),
            project_root=str(limits.project_root),
            tool_specs=[],
        )
    ).text


def _session_id(limits: RunLimits) -> str:
    """运行时解析 session_id（Bug-2 修复）。

    优先取运行 config（CLI 经 runner.config 注入真实会话 id——RunLimits 在
    服务装配期构建、session_id 不能烘焙进缓存图）；单测/直跑无 config 时
    回退 limits.session_id。
    """
    try:
        config = get_config() or {}
    except RuntimeError:  # 无图运行上下文
        return limits.session_id
    configurable = config.get("configurable") or {}
    return str(configurable.get("session_id") or limits.session_id)


def _merge_usage(base: dict[str, Any], usage: Usage) -> dict[str, Any]:
    """把一次 LLM 调用用量并入 mode_usage 累计通道（LastValue 读改写）。

    ``Usage`` 仅含 token 计数（无 cost）；cost 沿既有 base 值透传。
    """
    return {
        "input_tokens": int(base.get("input_tokens") or 0) + usage.input_tokens,
        "output_tokens": int(base.get("output_tokens") or 0) + usage.output_tokens,
        "cost": float(base.get("cost") or 0.0),
    }


async def stream_call(
    model: BaseChatModel,
    *,
    system: str,
    user_text: str,
    history: list[Any],
    turn: int,
) -> tuple[str, str | None, Usage]:
    """模式级一次 LLM 流式调用：text/thinking 透传为 AgentEvent。

    返回 (文本, 错误, 本次调用用量)；调用方把用量并入 ``mode_usage`` 通道
    （裁决-2：finish 全量聚合 = worker node_results + 模式级调用份额）。
    规划/检查阶段不传 tools、不执行工具调用（tool_call 块忽略）；usage 经内部
    标计入 BridgeContext（预算耗尽判定用）。
    """
    msgs: list[Any] = [SystemMessage(content=system), *history]
    msgs.append(HumanMessage(content=user_text))
    parts: list[str] = []
    delta_in = 0
    delta_out = 0
    error: str | None = None
    try:
        async for chunk in model.astream(msgs):
            texts = ChunkReader.text_blocks(chunk)
            reasons = ChunkReader.reasoning_blocks(chunk)
            for text in texts:
                parts.append(text)
                emit_kind("text_delta", turn=turn, text=text)
            for text in reasons:
                emit_kind("thinking_delta", turn=turn, text=text)
            usage = ChunkReader.usage(chunk)
            if usage is not None:
                delta_in += usage.input_tokens
                delta_out += usage.output_tokens
    except ProviderError as exc:
        error = str(getattr(exc, "message", "") or "provider error")
    usage_total = Usage(input_tokens=delta_in, output_tokens=delta_out)
    emit_usage(turn, usage_total)
    return "".join(parts), error, usage_total


def _last_ai_text(messages: list[Any]) -> str:
    """取 worker 子图最终 AIMessage 的文本（NodeOutcome.report）。"""
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            content = message.content
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return "".join(
                    str(block.get("text") or "")
                    for block in content
                    if isinstance(block, dict)
                )
            return str(content)
    return ""


def _usage_of(result: dict[str, Any]) -> UsageSummary:
    """NodeOutcome dump（snake_case）→ UsageSummary。"""
    raw = dict(result.get("usage_delta") or {})
    return UsageSummary(
        input_tokens=int(raw.get("input_tokens") or 0),
        output_tokens=int(raw.get("output_tokens") or 0),
        cost=float(raw.get("cost") or 0.0),
    )


def _outcome_of(item: dict[str, Any], final: dict[str, Any]) -> dict[str, Any]:
    """worker 子图终态 → NodeOutcome dump（stop_reason 非空即 failed）。

    内部通道统一 snake_case 键（``model_dump()`` 默认字段名），只被
    collect / checker / finish 消费，不直接出事件。
    """
    stop = str(final.get("stop_reason") or "")
    failed = bool(stop)
    stop_error = dict(final.get("stop_error") or {})
    outcome = NodeOutcome(
        node_id=str(item.get("id") or ""),
        seq=int(item.get("seq") or 0),
        status="failed" if failed else "completed",
        report=_last_ai_text(list(final.get("messages") or [])),
        usage_delta=UsageSummary(
            input_tokens=int((final.get("budget") or {}).get("input_tokens", 0)),
            output_tokens=int((final.get("budget") or {}).get("output_tokens", 0)),
            cost=float((final.get("budget") or {}).get("cost", 0.0)),
        ).model_dump(),
        error=str(stop_error.get("message")) if failed and stop_error else None,
    )
    return outcome.model_dump()


def _worker_send(
    item: PlanItem,
    *,
    permission: PermissionState,
    overall: str,
    results_by_id: dict[str, str],
    title_by_id: dict[str, str],
    agent_prefix: str,
) -> Send:
    """为单个计划节点构造 worker Send 载荷（nonce 批次盐随载荷存检查点）。"""
    return Send(
        "worker",
        WorkerInput(
            item=item.model_dump(by_alias=True),
            agent=item.agent or f"{agent_prefix}:{item.seq}",
            nonce=uuid.uuid4().hex[:8],
            task_text=node_prompt(item, overall, results_by_id, title_by_id),
            permission=permission,
        ),
    )


def make_send_router(*, terminal: str, agent_prefix: str):
    """条件边路由器工厂（dispatch / collect / checker 共用）。

    规则（纯函数，只读 state，不落库）：
    - ``stop_reason`` 非空 → 终止节点（finish / checker）；
    - ``pending`` 为空或 ``plan_items`` 缺失 → 终止节点；
    - 否则按 ``topo_layers`` 依赖就绪（``depends_on`` 全部 completed）选出
      下一个可执行层，返回 ``[Send("worker", ...), ...]``。

    ``terminal``：plan_execute / dispatch 与 collect 收口传 ``"finish"``；
    multi_agent 的 collect 传 ``"checker"``（先审阅再收口）。
    """

    def route(state: ModeState):
        if state.get("stop_reason"):
            return terminal
        pending = set(state.get("pending") or [])
        items = [
            PlanItem.model_validate(d) for d in (state.get("plan_items") or [])
        ]
        if not pending or not items:
            return terminal
        results = list(state.get("node_results") or [])
        completed = {
            str(r.get("node_id")) for r in results if r.get("status") == "completed"
        }
        results_by_id = {
            str(r.get("node_id")): str(r.get("report") or "") for r in results
        }
        title_by_id = {item.id: item.title for item in items}
        permission: PermissionState = state.get("permission") or {
            "mode": "default",
            "yolo_armed": False,
            "allowlist": [],
        }
        overall = state.get("input_text", "")
        for layer in topo_layers(items) or []:
            runnable = [
                item
                for item in layer
                if item.id in pending
                and all(dep in completed for dep in item.depends_on)
            ]
            if runnable:
                return [
                    _worker_send(
                        item,
                        permission=permission,
                        overall=overall,
                        results_by_id=results_by_id,
                        title_by_id=title_by_id,
                        agent_prefix=agent_prefix,
                    )
                    for item in runnable
                ]
        # pending 非空但无可执行节点（依赖失败/取消）：终止
        return terminal

    return route


# ── 节点工厂（plan_execute / multi_agent 共享）────────────────────────────────


def make_orchestrator_node(
    model: BaseChatModel,
    assembler: PromptAssembler,
    limits: RunLimits,
    *,
    mode: str,
):
    """planner / 编排器节点：LLM 拆解（turn=1），失败写 stop（provider_error）。"""

    async def orchestrator_node(state: ModeState) -> dict[str, Any]:
        system = _system_text(assembler, limits, mode)
        history = list(state.get("messages") or [])[:-1]
        user_text = f"{state.get('input_text', '')}\n{PLANNER_INSTRUCTION}"
        plan_text, error, usage = await stream_call(
            model, system=system, user_text=user_text, history=history, turn=1
        )
        mode_usage = _merge_usage(state.get("mode_usage") or {}, usage)
        if error is not None:
            return {
                "mode_usage": mode_usage,
                "plan_text": "",
                "stop_reason": "provider_error",
                "stop_note": "上游调用失败，终止",
                "stop_error": error_payload(error, retriable=False),
            }
        return {
            "mode_usage": mode_usage,
            "plan_text": plan_text,
            "messages": [AIMessage(content=plan_text)],
        }

    return orchestrator_node


def make_worker_node(react_compiled: Any):
    """worker wrapper 节点（预案形态，spike (m)）。

    ``ainvoke`` 七节点 ReAct 编译子图（共享 checkpointer，手动确定性
    checkpoint_ns = worker:{agent}:{nonce}）；agent 标签经 initial_state 写入
    子图 state，guard 发 agent_bind → 桥接登记 ns→agent。产出 NodeOutcome，
    只写父级 ``node_results``（operator.add）通道。
    """

    async def worker_node(state: WorkerInput) -> dict[str, Any]:
        config = get_config()
        base = dict(config.get("configurable") or {})
        ns = f"worker:{state['agent']}:{state['nonce']}"
        sub_config = {
            **config,
            "configurable": {**base, "checkpoint_ns": ns},
        }
        item = dict(state["item"])
        permission: PermissionState = state["permission"]
        snapshot = await react_compiled.aget_state(sub_config)
        if snapshot.next:  # 断点/中断恢复：子图从自身检查点续跑
            final = await react_compiled.ainvoke(None, config=sub_config)
        else:
            init = initial_state(state["task_text"], permission=permission)
            init["agent"] = state["agent"]
            final = await react_compiled.ainvoke(init, config=sub_config)
        return {"node_results": [_outcome_of(item, dict(final or {}))]}

    return worker_node


def make_dispatch_node(
    tasks: PlanTaskStore,
    limits: RunLimits,
    *,
    agent_prefix: str,
    cycle_note: str,
):
    """dispatch 节点：parse（失败回退单节点）→ tasks 落库 → topo 环检测。

    只返回纯 state 更新（plan_items / layer / pending 或 stop_*），下一跳由
    ``make_send_router`` 条件边决定（含 planner 失败直达 finish 的路径）。
    """

    async def dispatch_node(state: ModeState) -> dict[str, Any]:
        if state.get("stop_reason"):  # planner/编排失败路径 → 路由器直达 finish
            return {}
        items = build_plan_items(
            state.get("plan_text", ""),
            state.get("input_text", ""),
            agent_prefix=agent_prefix,
        )
        for item in items:
            await tasks.create(
                PlanNode(
                    id=item.id,
                    session_id=_session_id(limits),
                    seq=item.seq,
                    title=item.title,
                    detail=item.detail,
                    depends_on=list(item.depends_on),
                )
            )
        stored = await tasks.list_nodes(_session_id(limits))
        stored_items = [
            PlanItem(
                id=n.id,
                seq=n.seq,
                title=n.title,
                detail=n.detail,
                depends_on=list(n.depends_on),
                agent="",
            )
            for n in stored
        ]
        if topo_layers(stored_items) is None:
            for node in stored:
                if node.status == "queued":
                    await tasks.transition(node.id, "canceled")
            return {
                "plan_items": [item.model_dump(by_alias=True) for item in items],
                "pending": [item.id for item in items],
                "stop_reason": "cycle",
                "stop_note": cycle_note,
                "stop_error": error_payload("计划存在循环依赖，无法执行"),
            }
        return {
            "plan_items": [item.model_dump(by_alias=True) for item in items],
            "layer": 0,
            "pending": [item.id for item in items],
        }

    return dispatch_node


def make_collect_node(
    tasks: PlanTaskStore,
    limits: RunLimits,
    *,
    stop_on_failure: bool = True,
):
    """collect 节点：节点终态落库 → 失败级联取消 → 推进 pending。

    只返回纯 state 更新；下一层派发 / 终止由 ``make_send_router`` 条件边决定。

    ``stop_on_failure``：plan_execute（默认 True）失败即级联取消 + stop；
    multi_agent 传 False——failed 不提前终止，交 checker 裁决（verdict fail
    且有返工计划 → failed 重排 queued 第二轮 Send；轮次用尽/无计划 → 收口时
    由 settle cancel_blocked + error），使返工路径可达（裁决-1）。
    """

    async def collect_node(state: ModeState) -> dict[str, Any]:
        results = list(state.get("node_results") or [])
        pending = list(state.get("pending") or [])
        pending_set = set(pending)
        # rework 场景下同一 node_id 会有多轮 outcome：保留本轮（最后写入）结果
        latest: dict[str, dict[str, Any]] = {}
        for result in results:
            node_id = str(result.get("node_id"))
            if node_id in pending_set:
                latest[node_id] = result
        recorded = list(latest.values())
        for result in recorded:
            failed = result.get("status") == "failed"
            node_id = str(result["node_id"])
            # 状态机：queued → running → completed/failed（两段式）
            await tasks.transition(node_id, "running")
            await tasks.transition(
                node_id,
                "failed" if failed else "completed",
                result="" if failed else str(result.get("report") or ""),
                error=str(result.get("error") or "") if failed else None,
            )
        done_ids = {str(r.get("node_id")) for r in recorded}
        remaining = [pid for pid in pending if pid not in done_ids]

        if any(r.get("status") == "failed" for r in recorded) and stop_on_failure:
            await tasks.cancel_blocked(_session_id(limits))
            return {
                "pending": remaining,
                "stop_reason": "node_failed",
                "stop_note": "节点执行失败，终止",
                "stop_error": error_payload("存在执行失败的节点，已取消下游依赖"),
            }
        return {"pending": remaining}

    return collect_node


def make_mode_finish_node():
    """finish 节点：usage_totals 全量聚合 → 唯一终止序列（error → text_delta →
    usage_summary → done，与 react finish 顺序一致）。

    全量口径（裁决-2，对齐旧版）：worker node_results 份额 + ``mode_usage``
    通道（planner/编排/检查者份额）——usage_summary、usage 表、报告 usage
    三处对齐，hydrate 预算重建不低估。
    """

    async def mode_finish_node(state: ModeState) -> dict[str, Any]:
        totals_in = 0
        totals_out = 0
        totals_cost = 0.0
        for result in state.get("node_results") or []:
            usage = _usage_of(dict(result))
            totals_in += usage.input_tokens
            totals_out += usage.output_tokens
            totals_cost += usage.cost
        mode_usage = dict(state.get("mode_usage") or {})
        totals_in += int(mode_usage.get("input_tokens") or 0)
        totals_out += int(mode_usage.get("output_tokens") or 0)
        totals_cost += float(mode_usage.get("cost") or 0.0)
        totals = UsageSummary(
            input_tokens=totals_in, output_tokens=totals_out, cost=totals_cost
        )

        stop_error = state.get("stop_error")
        if stop_error:
            emit_kind(
                "error",
                error=AgentError(
                    message=str(stop_error.get("message") or "unknown error"),
                    retriable=bool(stop_error.get("retriable", False)),
                    fatal=bool(stop_error.get("fatal", False)),
                ),
            )
        note = str(state.get("stop_note") or "")
        if note:
            emit_kind("text_delta", text=note)
        emit_kind("usage_summary", usage=totals)
        emit_kind("done", usage=totals)
        update: dict[str, Any] = {
            "usage_totals": totals.model_dump(by_alias=True),
        }
        if note:
            update["messages"] = [AIMessage(content=note)]
        return update

    return mode_finish_node


def make_checker_node(
    model: BaseChatModel,
    assembler: PromptAssembler,
    limits: RunLimits,
    tasks: PlanTaskStore,
    *,
    agent_prefix: str,
    review_rounds: int = REVIEW_ROUNDS,
):
    """checker 节点（Multi-Agent 检查者闭环）。

    审阅（``[status] title：body`` 逐节点）→ verdict 判定：
    - pass / 检查者调用失败（不否定已完成执行）/ 轮次用尽 → 收口；
      收口仍有 failed → cancel_blocked + stop（退出码 2 由 headless 判定）；
    - fail 且轮次未用尽 → failed 重排 queued + 追加检查者新计划节点
      （fallback=False）→ 更新 pending，由 ``make_send_router`` 派发下一轮
      worker（agent 标签 seq 连续递增）；
    - 判 fail 但既无失败节点也无新计划 → 终止。
    """

    async def checker_node(state: ModeState) -> dict[str, Any]:
        if state.get("stop_reason"):
            return {}
        rounds = int(state.get("rework_rounds", 0))
        turn = rounds + 2
        nodes = await tasks.list_nodes(_session_id(limits))
        node_dumps = [n.model_dump() for n in nodes]
        system = _system_text(assembler, limits, "multi_agent")
        text, error, usage = await stream_call(
            model,
            system=system,
            user_text=checker_message_text(node_dumps, state.get("input_text", "")),
            history=[],
            turn=turn,
        )
        verdict = "pass" if error is not None else verdict_of(text)
        update: dict[str, Any] = {
            "verdict": verdict,
            "mode_usage": _merge_usage(state.get("mode_usage") or {}, usage),
            "messages": [AIMessage(content=text)] if text else [],
        }

        async def settle() -> dict[str, Any]:
            """收口：仍有 failed → cancel_blocked + error（节点执行失败）。"""
            settled = {**update, "rework_rounds": rounds}
            failed_now = [n for n in nodes if n.status == "failed"]
            if failed_now:
                await tasks.cancel_blocked(_session_id(limits))
                settled.update(
                    {
                        "stop_reason": "node_failed",
                        "stop_note": "节点执行失败，终止",
                        "stop_error": error_payload(
                            "存在执行失败的节点，已取消下游依赖"
                        ),
                    }
                )
            return settled

        if verdict == "pass" or rounds >= review_rounds:
            return await settle()

        # 返工：failed 重排 queued + 检查者新计划追加节点
        failed_nodes = [n for n in nodes if n.status == "failed"]
        for n in failed_nodes:
            await tasks.transition(n.id, "queued")
        extra = build_plan_items(
            text, "", fallback=False, agent_prefix=agent_prefix
        )
        if not failed_nodes and not extra:
            return await settle()
        stored = await tasks.list_nodes(_session_id(limits))
        extra_seq_start = max((n.seq for n in stored), default=0)
        for offset, item in enumerate(extra):
            await tasks.create(
                PlanNode(
                    id=item.id,
                    session_id=_session_id(limits),
                    seq=item.seq,
                    title=item.title,
                    detail=item.detail,
                    depends_on=list(item.depends_on),
                )
            )
            item.seq = extra_seq_start + offset + 1
            item.agent = f"{agent_prefix}:{item.seq}"
        plan_items = list(state.get("plan_items") or []) + [
            item.model_dump(by_alias=True) for item in extra
        ]
        # stored 快照取自 create 之前，新追加节点需并入 pending 交路由器派发
        queued_ids = [n.id for n in stored if n.status == "queued"]
        queued_ids += [item.id for item in extra if item.id not in queued_ids]
        return {
            **update,
            "rework_rounds": rounds + 1,
            "plan_items": plan_items,
            "pending": queued_ids,
        }

    return checker_node


# ── 图构建 ────────────────────────────────────────────────────────────────────


def build_plan_execute_graph(
    *,
    model: BaseChatModel,
    limits: RunLimits,
    assembler: PromptAssembler,
    tasks: PlanTaskStore,
    react_compiled: Any,
    checkpointer: BaseCheckpointSaver | None = None,
) -> Any:
    """编译 Plan-Execute 模式图（planner → dispatch → Send×worker → collect → finish）。

    dispatch / collect 的出边均为条件边（``make_send_router``）：
    worker Send 列表或 finish，避免 ``Command(goto)`` 与静态边并发触发。
    """
    graph = StateGraph(ModeState)
    graph.add_node(
        "planner", make_orchestrator_node(model, assembler, limits, mode="plan_execute")
    )
    graph.add_node(
        "dispatch",
        make_dispatch_node(
            tasks, limits, agent_prefix="plan-execute", cycle_note="计划拆解失败，终止"
        ),
    )
    graph.add_node("worker", make_worker_node(react_compiled))
    graph.add_node("collect", make_collect_node(tasks, limits))
    graph.add_node("finish", make_mode_finish_node())

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "dispatch")
    graph.add_edge("worker", "collect")
    graph.add_conditional_edges(
        "dispatch",
        make_send_router(terminal="finish", agent_prefix="plan-execute"),
        ["worker", "finish"],
    )
    graph.add_conditional_edges(
        "collect",
        make_send_router(terminal="finish", agent_prefix="plan-execute"),
        ["worker", "finish"],
    )
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=checkpointer)
