"""Multi-Agent 模式图（T09-4）：编排器 / Send 并行 / 检查者闭环与返工。"""

from __future__ import annotations

import os
from typing import Any

from ._helpers import make_mode_env, run_mode


async def test_multi_agent_happy_path_verdict_pass(tmp_path: Any) -> None:
    """pass 判定：worker agent 标签、checker 审阅文本、单 done、任务全完成。"""
    graph, config, tasks, conn = await make_mode_env(tmp_path, "multi_agent")
    events, _ctx = await run_mode(graph, config)
    dones = [event for event in events if event.type == "done"]
    assert len(dones) == 1 and dones[0].agent is None
    agents = {event.agent for event in events if event.agent}
    assert agents == {"multi-agent:1", "multi-agent:2"}
    checker_text = "".join(
        event.text or ""
        for event in events
        if event.type == "text_delta" and event.agent is None
    )
    assert "verdict" in checker_text  # 检查者审阅输出（流式分片聚合）
    rows = await tasks.list_nodes("s1")
    assert [row.status for row in rows] == ["completed", "completed"]

    # QA：显式关闭连接，避免 aiosqlite 线程在事件循环关闭后报错
    await conn.close()


async def test_multi_agent_rework_round_completes_extra_node(tmp_path: Any) -> None:
    """fail 判定 + 返工计划：追加节点派发执行（seq 递增 agent 标签），单 done。"""
    os.environ["DELTA_FAKE_VERDICT"] = "fail"
    try:
        graph, config, tasks, conn = await make_mode_env(tmp_path, "multi_agent")
        events, _ctx = await run_mode(graph, config)
    finally:
        os.environ.pop("DELTA_FAKE_VERDICT", None)
    assert sum(1 for event in events if event.type == "done") == 1
    agents = {event.agent for event in events if event.agent}
    assert "multi-agent:3" in agents  # 返工节点 agent 标签连续递增
    rows = await tasks.list_nodes("s1")
    assert [row.status for row in rows] == ["completed", "completed", "completed"]
    assert rows[2].title == "补充执行"

    # QA：显式关闭连接，避免 aiosqlite 线程在事件循环关闭后报错
    await conn.close()


async def test_multi_agent_fail_without_rework_settles(tmp_path: Any) -> None:
    """判 fail 但既无失败节点也无新计划（空返工计划）→ 直接收口，不派发。"""
    os.environ["DELTA_FAKE_VERDICT"] = "fail"
    os.environ["DELTA_FAKE_REWORK_PLAN"] = "[]"
    try:
        graph, config, tasks, conn = await make_mode_env(tmp_path, "multi_agent")
        events, _ctx = await run_mode(graph, config)
    finally:
        os.environ.pop("DELTA_FAKE_VERDICT", None)
        os.environ.pop("DELTA_FAKE_REWORK_PLAN", None)
    assert sum(1 for event in events if event.type == "done") == 1
    agents = {event.agent for event in events if event.agent}
    assert agents == {"multi-agent:1", "multi-agent:2"}
    rows = await tasks.list_nodes("s1")
    assert [row.status for row in rows] == ["completed", "completed"]

    # QA：显式关闭连接，避免 aiosqlite 线程在事件循环关闭后报错
    await conn.close()


async def test_multi_agent_orchestrator_error_exit_semantics(tmp_path: Any) -> None:
    """编排器 provider 失败 → error 事件（engine_fatal 判定依据）+ 唯一 done。"""
    from delta_agent_langgraph_core.llm.fake import FakeChatModel

    graph, config, tasks, conn = await make_mode_env(
        tmp_path, "multi_agent", model=FakeChatModel(mode="error")
    )
    events, _ctx = await run_mode(graph, config)
    errors = [event for event in events if event.type == "error"]
    assert len(errors) == 1 and errors[0].agent is None
    assert events[-1].type == "done"
    assert not await tasks.list_nodes("s1")

    # QA：显式关闭连接，避免 aiosqlite 线程在事件循环关闭后报错
    await conn.close()


async def test_multi_agent_cycle_plan_cancels(tmp_path: Any) -> None:
    """成环计划 → cycle 文案「任务拆解失败，终止」+ canceled。"""
    os.environ["DELTA_FAKE_PLAN_CYCLE"] = "1"
    try:
        graph, config, tasks, conn = await make_mode_env(tmp_path, "multi_agent")
        events, _ctx = await run_mode(graph, config)
    finally:
        os.environ.pop("DELTA_FAKE_PLAN_CYCLE", None)
    notes = [
        event.text for event in events if event.type == "text_delta" and event.agent is None
    ]
    assert any("任务拆解失败，终止" in (text or "") for text in notes)
    assert [row.status for row in await tasks.list_nodes("s1")] == ["canceled", "canceled"]

    # QA：显式关闭连接，避免 aiosqlite 线程在事件循环关闭后报错
    await conn.close()


async def test_multi_agent_failed_node_rework_round_reachable(tmp_path: Any) -> None:
    """裁决-1：collect 对 failed 不提前 stop（stop_on_failure=False）——
    worker 失败（--max-turns 1 语义）后 checker verdict fail + 返工计划 →
    第二轮 Send 可达（含追加节点），轮次用尽收口 cancel_blocked + error。
    """
    os.environ["DELTA_FAKE_VERDICT"] = "fail"
    try:
        graph, config, tasks, conn = await make_mode_env(
            tmp_path, "multi_agent", max_turns=1
        )
        events, _ctx = await run_mode(graph, config)
    finally:
        os.environ.pop("DELTA_FAKE_VERDICT", None)
    # 返工路径可达：追加节点 multi-agent:3 被第二轮派发（若 collect 提前 stop
    # 则 checker 拿到空返回、永不派发 3 号）。链式计划下 2 号依赖 1 号且 1 号
    # 始终失败，第二轮仅派发 1 号与 3 号（2 号最终被 cancel_blocked 级联取消）
    agents = {event.agent for event in events if event.agent}
    assert agents == {"multi-agent:1", "multi-agent:3"}
    assert sum(1 for event in events if event.type == "done") == 1
    assert events[-1].type == "done"
    # 轮次用尽收口：第二轮仍失败 → settle cancel_blocked + node_failed error
    errors = [event for event in events if event.type == "error"]
    assert any("存在执行失败的节点" in (e.error.message if e.error else "") for e in errors)
    rows = await tasks.list_nodes("s1")
    assert len(rows) == 3
    assert [row.status for row in rows] == ["failed", "canceled", "failed"]
    assert rows[2].title == "补充执行"

    # QA：显式关闭连接，避免 aiosqlite 线程在事件循环关闭后报错
    await conn.close()
