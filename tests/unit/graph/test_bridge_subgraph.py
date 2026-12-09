"""桥接层模式图行为（T09-3/T09-4）：ns→agent 登记、agent 注入、子图终端抑制。

对齐 spike (k)(l)：根图事件 ns=[] → agent 恒 None；worker 子图事件经
agent_bind 登记映射并注入 agent 标签；suppress_subgraph_terminal 抑制
worker 级 done/usage_summary。
"""

from __future__ import annotations

from typing import Any

from .modes._helpers import make_mode_env, run_mode


async def test_agent_labels_and_root_none_plan_execute(tmp_path: Any) -> None:
    """plan_execute：worker 事件 agent 非空（plan-execute:N），主图事件恒 None。"""
    graph, config, _tasks, _conn = await make_mode_env(tmp_path, "plan_execute")
    events, ctx = await run_mode(graph, config)
    assert events
    for event in events:
        if event.agent is not None:
            assert event.agent.startswith("plan-execute:")
    root_events = [
        event
        for event in events
        if event.type in ("done", "usage_summary", "text_delta", "tool_call_start")
    ]
    root_none = [event for event in root_events if event.agent is None]
    worker_labeled = [event for event in root_events if event.agent is not None]
    assert root_none and worker_labeled  # 两类事件都存在（planner + worker）
    assert any(event.type == "tool_call_start" for event in worker_labeled)
    # ns→agent 映射已登记（agent_bind 消费）
    assert ctx.agent_by_ns
    assert set(ctx.agent_by_ns.values()) <= {"plan-execute:1", "plan-execute:2"}


async def test_worker_terminal_suppressed_unique_done(tmp_path: Any) -> None:
    """worker 级 done/usage_summary 被抑制；全流唯一 mode 级 done 结尾。"""
    graph, config, _tasks, _conn = await make_mode_env(tmp_path, "plan_execute")
    events, _ctx = await run_mode(graph, config)
    dones = [event for event in events if event.type == "done"]
    assert len(dones) == 1
    assert dones[0].agent is None
    assert events[-1].type == "done"
    worker_usages = [
        event for event in events if event.type == "usage_summary" and event.agent
    ]
    assert worker_usages == []


async def test_agent_labels_multi_agent(tmp_path: Any) -> None:
    """multi_agent：worker 事件 agent 标签 multi-agent:N；checker/finish 为 None。"""
    graph, config, _tasks, _conn = await make_mode_env(tmp_path, "multi_agent")
    events, ctx = await run_mode(graph, config)
    labeled = [event for event in events if event.agent]
    assert labeled
    assert all(event.agent.startswith("multi-agent:") for event in labeled)
    dones = [event for event in events if event.type == "done"]
    assert len(dones) == 1 and dones[0].agent is None
    assert set(ctx.agent_by_ns.values()) <= {"multi-agent:1", "multi-agent:2"}
