"""并行通道断言（T09-3 验收）：node_results 唯一 reducer 通道 + Send 双写合并。

红线 4（§8 / A1.4）：并行 worker 分支只写 ``node_results``（operator.add），
无 ``InvalidUpdateError``；其余通道同一 super-step 单写者。
"""

from __future__ import annotations

import operator
from typing import Any

from langgraph.graph.state import StateGraph
from tests.unit.graph.modes._helpers import PARALLEL_PLAN_JSON, make_mode_env, run_mode

from delta_agent_langgraph_core.graph.modes.state import ModeState


def test_channel_reducers_declaration() -> None:
    """node_results 是唯一带 reducer 的并行写通道（operator.add）。"""
    import typing

    hints = typing.get_type_hints(ModeState, include_extras=True)
    annotated = {
        name: ann.__metadata__
        for name, ann in hints.items()
        if hasattr(ann, "__metadata__") and ann.__metadata__
    }
    assert set(annotated) == {"messages", "node_results"}
    assert annotated["node_results"][0] is operator.add


async def test_parallel_branches_merge_into_node_results(tmp_path: Any) -> None:
    """独立双节点 Send 并行：终态 node_results 合并 2 条 outcome，无通道冲突。"""
    import os

    os.environ["DELTA_FAKE_PLAN"] = PARALLEL_PLAN_JSON
    try:
        graph, config, tasks, _conn = await make_mode_env(tmp_path, "plan_execute")
        events, _ctx = await run_mode(graph, config)
        snapshot = await graph.aget_state(config)
    finally:
        os.environ.pop("DELTA_FAKE_PLAN", None)
    values = snapshot.values
    assert len(values.get("node_results") or []) == 2  # reducer 合并双写
    outcomes = {row["node_id"]: row for row in values["node_results"]}
    assert all(row["status"] == "completed" for row in outcomes.values())
    assert values.get("pending") == []  # collect 收口清空
    rows = await tasks.list_nodes("s1")
    assert [row.status for row in rows] == ["completed", "completed"]
    assert sum(1 for event in events if event.type == "done") == 1


async def test_state_graph_compiles_with_mode_state() -> None:
    """ModeState 可直接装配 StateGraph（通道 schema 合法）。"""
    graph = StateGraph(ModeState)
    assert "node_results" in graph.channels
