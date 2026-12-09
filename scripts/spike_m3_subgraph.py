#!/usr/bin/env python3
"""M3 子图 API 实证 spike（T09-1）：(k) Send 并行 ns 形态 / (l) Send 分支 interrupt 恢复 /
(m) 注册子图 input/output 过滤与 wrapper ainvoke 事件透传。

本模块的「spike」指的是对 langgraph 1.2.25 具体行为的一次性实证脚本，
不是产品代码（结论回写 docs/spike-langgraph-api.md M3 章节）。

用法::

    uv run python scripts/spike_m3_subgraph.py
"""

from __future__ import annotations

import asyncio
import json
import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, Send, interrupt

# ── (k) Send 并行下 StreamPart.ns 精确形态 ────────────────────────────────────


class KState(TypedDict):
    payloads: Annotated[list[int], operator.add]
    layer: int


async def k_dispatcher(state: KState) -> dict[str, Any]:
    """按层派发：两个并行分支同 super-step。"""
    return Command(
        goto=[Send("worker", {"i": 0}), Send("worker", {"i": 1})],
        update={"layer": 1},
    )


async def k_worker(state: dict[str, Any]) -> dict[str, Any]:
    """并行分支：发 custom 事件 + 写 reducer 通道。"""
    writer = get_stream_writer()
    writer({"type": "branch_marker", "i": state["i"]})
    await asyncio.sleep(0.01)
    return {"payloads": [state["i"]]}


def build_k_graph() -> Any:
    graph = StateGraph(KState)
    graph.add_node("dispatcher", k_dispatcher)
    graph.add_node("worker", k_worker)
    graph.add_edge(START, "dispatcher")
    graph.add_edge("worker", END)
    return graph.compile(checkpointer=InMemorySaver())


async def spike_k() -> dict[str, Any]:
    app = build_k_graph()
    config = {"configurable": {"thread_id": "k"}}
    parts: list[dict[str, Any]] = []
    async for part in app.astream(
        {"payloads": [], "layer": 0},
        config,
        stream_mode=["messages", "custom", "updates"],
        subgraphs=True,
        version="v2",
    ):
        parts.append(
            {
                "type": part.get("type"),
                "ns": list(part.get("ns") or ()),
                "data_shape": sorted((part.get("data") or {}).keys())
                if isinstance(part.get("data"), dict)
                else repr(type(part.get("data")).__name__),
            }
        )
    markers = [p for p in parts if p["type"] == "custom"]
    final = await app.aget_state({"configurable": {"thread_id": "k"}})
    branch_ns = sorted({json.dumps(m["ns"]) for m in markers})
    return {
        "parts": parts,
        "branch_marker_count": len(markers),
        "distinct_branch_ns": branch_ns,
        "final_payloads": final.values.get("payloads"),
        "root_ns_is_empty_tuple": all(
            p["ns"] == [] for p in parts if p["type"] == "updates" and "layer" in str(p)
        ),
    }


# ── (l) Send 分支内 interrupt → 父级 resume 恢复路径 ──────────────────────────


class SubState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    answers: list[dict[str, Any]]


class SubOutput(TypedDict):
    answers: list[dict[str, Any]]


async def sub_confirm(state: SubState) -> dict[str, Any]:
    """interrupt 首句（子图内确认节点）。"""
    answers = interrupt({"kind": "delta_confirm", "requests": [{"id": "r1", "tool": "write_file"}]})
    return {"answers": [dict(a) for a in (answers or [])]}


def build_sub_graph() -> Any:
    graph = StateGraph(SubState)
    graph.add_node("confirm", sub_confirm)
    graph.add_edge(START, "confirm")
    graph.add_edge("confirm", END)
    return graph.compile()


class LState(TypedDict):
    results: Annotated[list[dict[str, Any]], operator.add]


async def l_dispatcher(state: LState) -> dict[str, Any]:
    return Command(
        goto=[Send("worker", {"messages": [HumanMessage(content="任务")]})],
        update={},
    )


def build_l_graph() -> Any:
    sub = build_sub_graph()
    graph = StateGraph(LState)
    graph.add_node("dispatcher", l_dispatcher)
    graph.add_node("worker", sub, input=SubState, output=SubOutput)
    graph.add_edge(START, "dispatcher")
    graph.add_edge("worker", END)
    return graph.compile(checkpointer=InMemorySaver())


async def spike_l() -> dict[str, Any]:
    app = build_l_graph()
    config = {"configurable": {"thread_id": "l"}}
    first_parts: list[dict[str, Any]] = []
    async for part in app.astream(
        {"results": []},
        config,
        stream_mode=["messages", "custom", "updates"],
        subgraphs=True,
        version="v2",
    ):
        first_parts.append(
            {
                "type": part.get("type"),
                "ns": list(part.get("ns") or ()),
                "has_interrupt": isinstance(part.get("data"), dict)
                and "__interrupt__" in (part.get("data") or {}),
            }
        )
    snapshot = await app.aget_state(config)
    tasks_info = [
        {
            "name": task.name,
            "ns": list(getattr(task, "checkpoint_ns", "") or ""),
            "interrupt_count": len(task.interrupts or ()),
            "interrupt_value": getattr(
                (task.interrupts or (None,))[0], "value", None
            )
            if task.interrupts
            else None,
        }
        for task in snapshot.tasks or ()
    ]
    # 父级 resume：与 MVP 相同的 Command(resume=[...]) 形态
    second_parts: list[dict[str, Any]] = []
    resumed_value: Any = None
    async for part in app.astream(
        Command(resume=[{"approved": True, "reason": "", "args": {}}]),
        config,
        stream_mode=["messages", "custom", "updates"],
        subgraphs=True,
        version="v2",
    ):
        second_parts.append(
            {
                "type": part.get("type"),
                "ns": list(part.get("ns") or ()),
                "keys": sorted((part.get("data") or {}).keys())
                if isinstance(part.get("data"), dict)
                else repr(type(part.get("data")).__name__),
            }
        )
    final = await app.aget_state(config)
    resumed_value = (final.values or {}).get("results")
    # resume 后子图 confirm 的 answers 通道（经 ns 读取子图 state）
    sub_values: dict[str, Any] | None = None
    try:
        sub_snapshot = await app.aget_state(
            {
                "configurable": {
                    "thread_id": "l",
                    "checkpoint_ns": next(
                        (
                            t["ns"]
                            for t in tasks_info
                            if t["interrupt_count"]
                        ),
                        "",
                    ),
                }
            }
        )
        sub_values = dict(sub_snapshot.values or {}).get("answers")
    except Exception as exc:  # noqa: BLE001
        sub_values = {"error": str(exc)}
    return {
        "first_parts": first_parts,
        "interrupt_seen_in_updates": any(p["has_interrupt"] for p in first_parts),
        "interrupt_part_ns": next(
            (p["ns"] for p in first_parts if p["has_interrupt"]), None
        ),
        "tasks_info": tasks_info,
        "second_parts": second_parts,
        "resume_reached_subgraph": bool(sub_values),
        "sub_answers_after_resume": sub_values,
        "final_results": resumed_value,
        "state_after_resume_next": list(snapshot.next),
    }


# ── (m) 注册子图 input/output 过滤 + wrapper ainvoke 事件透传 ─────────────────


class SubStateM(TypedDict):
    inner: str


class SubOutM(TypedDict):
    node_results: list[dict[str, Any]]


async def sub_inner_node(state: SubStateM) -> dict[str, Any]:
    """子图节点：写 inner 通道 + 发 custom 事件（不写 node_results）。"""
    writer = get_stream_writer()
    writer({"type": "inner_marker", "text": "from-sub"})
    return {"inner": "done"}


def build_sub_m() -> Any:
    graph = StateGraph(SubStateM)
    graph.add_node("inner", sub_inner_node)
    graph.add_edge(START, "inner")
    graph.add_edge("inner", END)
    return graph.compile()


class MState(TypedDict):
    node_results: Annotated[list[dict[str, Any]], operator.add]
    inner: str


def build_m_direct() -> Any:
    """主案形态：react 子图直注册，output 声明 node_results（子图无该通道）。"""
    sub = build_sub_m()
    graph = StateGraph(MState)
    graph.add_node("worker", sub, input=SubStateM, output=SubOutM)
    graph.add_edge(START, "worker")
    graph.add_edge("worker", END)
    return graph.compile(checkpointer=InMemorySaver())


async def build_m_wrapper(*, with_interrupt: bool = False) -> Any:
    """预案形态：wrapper 节点 ainvoke 子图（手动 checkpoint_ns），归集 node_results。

    - ``with_interrupt=False``：用无 interrupt 的 sub_m，验证事件透传与 node_results 归集；
    - ``with_interrupt=True``：用含 interrupt 的 sub_graph，验证父级可见性与 resume 恢复。
    """
    sub = build_sub_m() if not with_interrupt else build_sub_graph()

    async def wrapper(state: dict[str, Any]) -> dict[str, Any]:
        from langgraph.config import get_config

        parent_config = get_config()
        base = dict(parent_config.get("configurable") or {})
        ns = f"worker:{state.get('agent') or 'n1'}"
        config = {**parent_config, "configurable": {**base, "checkpoint_ns": ns}}
        snapshot = await sub.aget_state(config)
        if snapshot.next:
            result = await sub.ainvoke(None, config=config)
        else:
            payload = dict(state.get("sub_input") or {})
            result = await sub.ainvoke(payload, config=config)
        return {"node_results": [{"status": "completed", "inner": result.get("inner")}]}

    graph = StateGraph(MState)
    graph.add_node("worker", wrapper)
    graph.add_edge(START, "worker")
    graph.add_edge("worker", END)
    return graph.compile(checkpointer=InMemorySaver())


class MPayload(TypedDict, total=False):
    node_results: Annotated[list[dict[str, Any]], operator.add]
    inner: str
    agent: str
    sub_input: dict[str, Any]


async def _run_m(
    app: Any, thread: str, payload: dict[str, Any]
) -> dict[str, Any]:
    config = {"configurable": {"thread_id": thread}}
    parts: list[dict[str, Any]] = []
    try:
        async for part in app.astream(
            payload,
            config,
            stream_mode=["messages", "custom", "updates"],
            subgraphs=True,
            version="v2",
        ):
            parts.append(
                {
                    "type": part.get("type"),
                    "ns": list(part.get("ns") or ()),
                    "data": part.get("data")
                    if isinstance(part.get("data"), dict)
                    and part.get("type") in ("custom", "updates")
                    else None,
                }
            )
        final = await app.aget_state(config)
        values = dict(final.values or {})
        error = None
    except Exception as exc:  # noqa: BLE001
        parts = []
        values = {}
        error = f"{type(exc).__name__}: {exc}"
    return {
        "parts": parts,
        "custom_markers": [p for p in parts if p["type"] == "custom"],
        "final_values": values,
        "error": error,
    }


async def spike_m() -> dict[str, Any]:
    direct = await _run_m(
        build_m_direct(), "m-direct", {"node_results": [], "inner": ""}
    )
    wrapper_app = await build_m_wrapper(with_interrupt=False)
    wrapper = await _run_m(
        wrapper_app,
        "m-wrapper",
        {"node_results": [], "inner": "", "agent": "plan-execute:1"},
    )
    wrapper_i_app = await build_m_wrapper(with_interrupt=True)
    config = {"configurable": {"thread_id": "m-wrapper-int"}}
    first = await _run_m(
        wrapper_i_app,
        "m-wrapper-int",
        {
            "node_results": [],
            "inner": "",
            "agent": "multi-agent:1",
            "sub_input": {"messages": [HumanMessage(content="任务")]},
        },
    )
    snapshot = await wrapper_i_app.aget_state(config)
    tasks_info = [
        {"name": t.name, "interrupts": len(t.interrupts or ())}
        for t in snapshot.tasks or ()
    ]
    second_parts: list[dict[str, Any]] = []
    try:
        async for part in wrapper_i_app.astream(
            Command(resume=[{"approved": True, "reason": "", "args": {}}]),
            config,
            stream_mode=["messages", "custom", "updates"],
            subgraphs=True,
            version="v2",
        ):
            second_parts.append(
                {
                    "type": part.get("type"),
                    "ns": list(part.get("ns") or ()),
                    "keys": sorted((part.get("data") or {}).keys())
                    if isinstance(part.get("data"), dict)
                    else repr(type(part.get("data")).__name__),
                }
            )
        final = await wrapper_i_app.aget_state(config)
        resumed_results = dict(final.values or {}).get("node_results")
        resume_error = None
    except Exception as exc:  # noqa: BLE001
        second_parts = []
        resumed_results = None
        resume_error = f"{type(exc).__name__}: {exc}"
    direct_node_results = (direct.get("final_values") or {}).get("node_results")
    return {
        "direct": direct,
        "wrapper": wrapper,
        "direct_output_missing_channel_result": direct_node_results,
        "direct_error": direct.get("error"),
        "wrapper_events_propagate": bool(wrapper.get("custom_markers")),
        "wrapper_event_ns": [p["ns"] for p in (wrapper.get("custom_markers") or [])],
        "wrapper_node_results": (wrapper.get("final_values") or {}).get("node_results"),
        "wrapper_parent_inner_leak": (wrapper.get("final_values") or {}).get("inner"),
        "wrapper_interrupt_first": first,
        "wrapper_interrupt_root_visible": any(
            isinstance(p.get("data"), dict) and "__interrupt__" in p["data"]
            for p in (first.get("parts") or [])
        ),
        "wrapper_parent_task_interrupts": tasks_info,
        "wrapper_resume_parts": second_parts,
        "wrapper_resume_results": resumed_results,
        "wrapper_resume_error": resume_error,
        "direct_inner_leak": (direct.get("final_values") or {}).get("inner"),
    }


async def main() -> None:
    result = {
        "k_send_parallel_ns": await spike_k(),
        "l_send_branch_interrupt": await spike_l(),
        "m_subgraph_io_filter": await spike_m(),
    }
    print("SPIKE_M3_BEGIN" + json.dumps(result, ensure_ascii=False, default=str) + "SPIKE_M3_END")


if __name__ == "__main__":
    asyncio.run(main())
