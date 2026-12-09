"""Plan-Execute 模式图（T09-3）：Send 分层并行 / 条件边路由 / 失败级联 / 事件契约。"""

from __future__ import annotations

import operator
from typing import Any

from delta_agent_langgraph_core.graph.modes.plan_execute import (
    make_collect_node,
    make_send_router,
)
from delta_agent_langgraph_core.graph.modes.planning import build_plan_items
from delta_agent_langgraph_core.graph.modes.state import ModeState, PlanItem

from ._helpers import PARALLEL_PLAN_JSON, make_mode_env, run_mode

# ── 通道纪律（红线 4：唯一 reducer 并行写通道）────────────────────────────────


def test_node_results_is_only_reduced_channel() -> None:
    """node_results 注解携带 operator.add reducer；其余通道为 LastValue。"""
    import typing

    hints = typing.get_type_hints(ModeState, include_extras=True)
    reducer = hints["node_results"].__metadata__[0]
    assert reducer is operator.add
    assert "add_messages" in hints["messages"].__metadata__[0].__name__


async def test_parallel_send_results_merged(tmp_path: Any) -> None:
    """两个独立节点 Send 并行执行：node_results 双写合并、任务均完成、唯一 done。"""
    import os

    os.environ["DELTA_FAKE_PLAN"] = PARALLEL_PLAN_JSON
    try:
        graph, config, tasks, conn = await make_mode_env(tmp_path, "plan_execute")
        events, _ctx = await run_mode(graph, config)
    finally:
        os.environ.pop("DELTA_FAKE_PLAN", None)
    done = [event for event in events if event.type == "done"]
    assert len(done) == 1 and done[0].agent is None
    agents = {e.agent for e in events if e.agent}
    assert agents == {"plan-execute:1", "plan-execute:2"}
    rows = await tasks.list_nodes("s1")
    assert [row.status for row in rows] == ["completed", "completed"]


# ── 事件契约（红线 2：worker 终端抑制 / 唯一 mode 级 done）───────────────────

    # QA：显式关闭连接，避免 aiosqlite 线程在事件循环关闭后报错
    await conn.close()


async def test_event_contract_unique_done_and_suppressed_worker_terminal(tmp_path: Any) -> None:
    """scripted 链式计划：单 done；worker 级 done/usage_summary 被抑制；agent 标签正确。"""
    graph, config, tasks, conn = await make_mode_env(tmp_path, "plan_execute")
    events, ctx = await run_mode(graph, config)
    dones = [event for event in events if event.type == "done"]
    assert len(dones) == 1 and dones[0].agent is None
    worker_terminal = [
        event
        for event in events
        if event.type in ("done", "usage_summary") and event.agent is not None
    ]
    assert worker_terminal == []  # 桥接层抑制 worker 终端事件
    assert events[-1].type == "done"
    labeled = [event for event in events if event.agent]
    assert labeled and all(e.agent.startswith("plan-execute:") for e in labeled)
    rows = await tasks.list_nodes("s1")
    assert [(row.seq, row.status) for row in rows] == [(1, "completed"), (2, "completed")]
    assert rows[0].result  # worker 报告落库
    assert ctx.budget_exhausted is False

    # QA：显式关闭连接，避免 aiosqlite 线程在事件循环关闭后报错
    await conn.close()


async def test_usage_summary_aggregates_full_usage(tmp_path: Any) -> None:
    """裁决-2：usage_summary 全量口径 = worker node_results + planner 份额。

    fake 剧本：每次 LLM 调用 100 in / 20 out——planner 1 次 + 每 worker 2 次
    （工具轮 + 终答轮）× 2 = 5 次 → 500/100（修复前仅 worker 400/80）。
    """
    graph, config, _tasks, conn = await make_mode_env(tmp_path, "plan_execute")
    events, _ctx = await run_mode(graph, config)
    summaries = [event for event in events if event.type == "usage_summary"]
    assert len(summaries) == 1 and summaries[0].agent is None
    assert summaries[0].usage.input_tokens == 500
    assert summaries[0].usage.output_tokens == 100
    assert summaries[-1].usage.input_tokens == events[-1].usage.input_tokens

    # QA：显式关闭连接，避免 aiosqlite 线程在事件循环关闭后报错
    await conn.close()


async def test_planner_provider_error_goes_to_finish(tmp_path: Any) -> None:
    """planner 失败 → stop provider_error → 条件边直达 finish（error → 唯一 done）。"""
    from delta_agent_langgraph_core.llm.fake import FakeChatModel

    graph, config, tasks, conn = await make_mode_env(
        tmp_path, "plan_execute", model=FakeChatModel(mode="error")
    )
    events, _ctx = await run_mode(graph, config)
    errors = [event for event in events if event.type == "error"]
    assert len(errors) == 1 and errors[0].agent is None
    assert events[-1].type == "done"
    assert not await tasks.list_nodes("s1")  # 未落任何计划节点

    # QA：显式关闭连接，避免 aiosqlite 线程在事件循环关闭后报错
    await conn.close()


async def test_cycle_plan_cancels_all(tmp_path: Any) -> None:
    """成环计划 → 环检测 → error 事件 + 全部节点 canceled + 唯一 done。"""
    import os

    os.environ["DELTA_FAKE_PLAN_CYCLE"] = "1"
    try:
        graph, config, tasks, conn = await make_mode_env(tmp_path, "plan_execute")
        events, _ctx = await run_mode(graph, config)
    finally:
        os.environ.pop("DELTA_FAKE_PLAN_CYCLE", None)
    errors = [event for event in events if event.type == "error"]
    assert len(errors) == 1
    assert "循环依赖" in (errors[0].error.message if errors[0].error else "")
    assert [row.status for row in await tasks.list_nodes("s1")] == ["canceled", "canceled"]
    assert sum(1 for event in events if event.type == "done") == 1
    # QA：显式关闭连接，避免 aiosqlite 线程在事件循环关闭后报错
    await conn.close()


# ── collect 节点：落库 + 失败级联 + 多轮去重 ──────────────────────────────────


def _outcome(node_id: str, seq: int, status: str, report: str = "") -> dict[str, Any]:
    """构造 NodeOutcome snake_case dump。"""
    return {
        "node_id": node_id,
        "seq": seq,
        "status": status,
        "report": report,
        "usage_delta": {"input_tokens": 10, "output_tokens": 5, "cost": 0.0},
        "error": "boom" if status == "failed" else None,
    }


async def test_collect_cascade_cancels_blocked(tmp_path: Any) -> None:
    """失败节点 → cancel_blocked 级联取消下游 + stop_reason=node_failed。"""
    tasks_store, conn, node_ids = await _store_with_chain(tmp_path)
    try:
        collect = make_collect_node(tasks_store, _limits(tmp_path))
        state: dict[str, Any] = {
            "node_results": [_outcome(node_ids["a"], 1, "failed")],
            "pending": [node_ids["a"], node_ids["b"]],
        }
        update = await collect(state)  # type: ignore[arg-type]
        assert update["stop_reason"] == "node_failed"
        assert update["pending"] == [node_ids["b"]]  # 已完成/失败节点移出 pending
        rows = {row.id: row for row in await tasks_store.list_nodes("s1")}
        assert rows[node_ids["a"]].status == "failed"
        assert rows[node_ids["b"]].status == "canceled"
    finally:
        await conn.close()


async def test_collect_dedupes_rework_rounds(tmp_path: Any) -> None:
    """rework 多轮：同一 node_id 多条 outcome 保留最后一条（最新结果落库）。"""
    tasks_store, conn, node_ids = await _store_with_chain(tmp_path)
    try:
        collect = make_collect_node(tasks_store, _limits(tmp_path))
        state: dict[str, Any] = {
            "node_results": [
                _outcome(node_ids["a"], 1, "failed"),
                _outcome(node_ids["a"], 1, "completed", "本轮成功"),
            ],
            "pending": [node_ids["a"], node_ids["b"]],
        }
        update = await collect(state)  # type: ignore[arg-type]
        assert "stop_reason" not in update
        rows = {row.id: row for row in await tasks_store.list_nodes("s1")}
        assert rows[node_ids["a"]].status == "completed"
        assert rows[node_ids["a"]].result == "本轮成功"
    finally:
        await conn.close()


async def test_collect_multi_agent_defers_failure(tmp_path: Any) -> None:
    """stop_on_failure=False（multi_agent）：failed 不提前 stop，交 checker 裁决。"""
    tasks_store, conn, node_ids = await _store_with_chain(tmp_path)
    try:
        collect = make_collect_node(
            tasks_store, _limits(tmp_path), stop_on_failure=False
        )
        state: dict[str, Any] = {
            "node_results": [_outcome(node_ids["a"], 1, "failed")],
            "pending": [node_ids["a"], node_ids["b"]],
        }
        update = await collect(state)  # type: ignore[arg-type]
        assert "stop_reason" not in update  # 不提前终止（返工路径可达）
        assert update["pending"] == [node_ids["b"]]
        rows = {row.id: row for row in await tasks_store.list_nodes("s1")}
        assert rows[node_ids["a"]].status == "failed"  # 已落库
        assert rows[node_ids["b"]].status == "queued"  # 不级联取消
    finally:
        await conn.close()


# ── 条件边路由器（make_send_router）──────────────────────────────────────────


def _router_state(**overrides: Any) -> dict[str, Any]:
    """构造路由器输入 state（camelCase plan_items dump，与 dispatch 写入一致）。"""
    items = build_plan_items(
        '[{"title": "A", "detail": "", "depends_on": []},'
        ' {"title": "B", "detail": "", "depends_on": [0]}]',
        "",
        agent_prefix="plan-execute",
    )
    state: dict[str, Any] = {
        "stop_reason": "",
        "pending": [item.id for item in items],
        "plan_items": [item.model_dump(by_alias=True) for item in items],
        "node_results": [],
        "input_text": "整体目标",
        "permission": {"mode": "default", "yolo_armed": False, "allowlist": []},
    }
    state.update(overrides)
    return state


def test_router_stop_reason_goes_terminal() -> None:
    """stop_reason 非空 → 终止节点。"""
    router = make_send_router(terminal="finish", agent_prefix="plan-execute")
    assert router(_router_state(stop_reason="cycle")) == "finish"


def test_router_empty_pending_goes_terminal() -> None:
    """pending 空 → 终止节点（收口路径）。"""
    router = make_send_router(terminal="checker", agent_prefix="multi-agent")
    assert router(_router_state(pending=[])) == "checker"


def test_router_dispatches_first_ready_layer() -> None:
    """依赖就绪层 → Send 列表；未就绪层不派发（层间串行）。"""
    router = make_send_router(terminal="finish", agent_prefix="plan-execute")
    out = router(_router_state())
    assert isinstance(out, list) and len(out) == 1
    send = out[0]
    assert send.node == "worker"
    assert send.arg["agent"] == "plan-execute:1"
    assert "整体任务：整体目标" in send.arg["task_text"]


def test_router_dispatches_parallel_independent_nodes() -> None:
    """无依赖双节点 → 2 个 Send（层内并行）。"""
    items = build_plan_items(
        '[{"title": "A", "detail": "", "depends_on": []},'
        ' {"title": "B", "detail": "", "depends_on": []}]',
        "",
        agent_prefix="plan-execute",
    )
    router = make_send_router(terminal="finish", agent_prefix="plan-execute")
    out = router(
        {
            "stop_reason": "",
            "pending": [item.id for item in items],
            "plan_items": [item.model_dump(by_alias=True) for item in items],
            "node_results": [],
            "input_text": "x",
            "permission": {"mode": "default", "yolo_armed": False, "allowlist": []},
        }
    )
    assert isinstance(out, list) and len(out) == 2


def test_router_unmet_deps_goes_terminal() -> None:
    """pending 节点依赖未完成（前序失败被取消）→ 终止。"""
    router = make_send_router(terminal="finish", agent_prefix="plan-execute")
    state = _router_state(node_results=[_outcome("ghost", 0, "failed")])
    # 只留依赖 A 的 B 在 pending（A 已被移出且未完成）→ 无可执行节点
    b_id = state["plan_items"][1]["id"]
    state["pending"] = [b_id]
    assert router(state) == "finish"


# ── 内部工具 ─────────────────────────────────────────────────────────────────


def _limits(tmp_path: Any) -> Any:
    """测试用 RunLimits。"""
    from delta_agent_langgraph_core.graph import RunLimits

    return RunLimits(
        max_turns=50,
        token_budget=100_000,
        project_root=tmp_path,
        session_id="s1",
        project_id="p1",
    )


async def _store_with_chain(tmp_path: Any) -> tuple[Any, Any, dict[str, str]]:
    """建 A→B 依赖链 tasks store。"""
    from delta_agent_langgraph_core.session import PlanNode, PlanTaskStore
    from delta_agent_langgraph_core.session.db import open_db
    from delta_agent_langgraph_core.session.migrations import MigrationRunner

    conn = await open_db(tmp_path / "agent.db")
    await MigrationRunner(conn).apply_all()
    store = PlanTaskStore(conn)
    a = await store.create(PlanNode(session_id="s1", title="A"))
    b = await store.create(PlanNode(session_id="s1", title="B", depends_on=[a]))
    return store, conn, {"a": a, "b": b}


def test_plan_item_validate_camel_roundtrip() -> None:
    """PlanItem camelCase dump → model_validate 往返一致（路由器读 state 依赖）。"""
    item = build_plan_items(
        '[{"title": "A", "detail": "", "depends_on": []}]', "", agent_prefix="p"
    )[0]
    dump = item.model_dump(by_alias=True)
    assert "dependsOn" in dump
    restored = PlanItem.model_validate(dump)
    assert restored.depends_on == item.depends_on
    assert restored.agent == item.agent
