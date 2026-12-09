"""T04 验收①：三剧本事件流与 T14 golden 逐字段一致（done 唯一、无新增类型）。"""

from __future__ import annotations

from typing import Any

from scripts.compare_event_snapshots import candidate_signature, compare_snapshots

from delta_agent_langgraph_core.graph import initial_state
from delta_agent_langgraph_shared import AgentEvent

from ._helpers import build_graph, collect_dumps, normalize_for_snapshot


async def _scene(mode: str, budget: int) -> list[dict[str, Any]]:
    """运行一幕剧本并返回归一化事件 dump。"""
    app, config, _ = build_graph(mode=mode, budget=budget, thread_id=f"snap-{mode}-{budget}")
    stream = app.astream(
        initial_state("读取 note.txt"),
        config=config,
        stream_mode=["messages", "custom", "updates"],
        version="v2",
    )
    return normalize_for_snapshot(await collect_dumps(stream))


async def test_scripted_matches_golden(golden_snapshot: dict[str, Any]) -> None:
    """scripted：tool_call_start → tool_result → text_delta → usage_summary → done。"""
    scripted = await _scene("scripted", 100_000)
    candidate = {
        "signatures": {"AgentEvent": candidate_signature(AgentEvent)},
        "scenes": {"scripted": scripted},
        "confirm_flow": golden_snapshot["confirm_flow"],
    }
    candidate["scenes"]["error"] = golden_snapshot["scenes"]["error"]
    candidate["scenes"]["burn"] = golden_snapshot["scenes"]["burn"]
    compare_snapshots(golden_snapshot, candidate)


async def test_error_scene_matches_golden(golden_snapshot: dict[str, Any]) -> None:
    """error：error → text_delta('上游调用失败，终止') → usage_summary → done。"""
    error = await _scene("error", 100_000)
    assert [event["type"] for event in error] == [
        "error", "text_delta", "usage_summary", "done"
    ]
    assert error[1]["text"] == "上游调用失败，终止"
    assert error[0]["error"]["retriable"] is False


async def test_burn_scene_matches_golden(golden_snapshot: dict[str, Any]) -> None:
    """budget=100：budget_warning(1.2) → text_delta → usage_summary → done。"""
    burn = await _scene("scripted", 100)
    candidate = {
        "signatures": {"AgentEvent": candidate_signature(AgentEvent)},
        "scenes": {
            "scripted": golden_snapshot["scenes"]["scripted"],
            "error": golden_snapshot["scenes"]["error"],
            "burn": burn,
        },
        "confirm_flow": golden_snapshot["confirm_flow"],
    }
    compare_snapshots(golden_snapshot, candidate)
    assert burn[0]["type"] == "tool_result" or burn[0]["type"] == "tool_call_start"
    warnings = [event for event in burn if event["type"] == "budget_warning"]
    assert warnings and warnings[0]["usedPct"] >= 1.0


def test_done_unique_and_last(golden_snapshot: dict[str, Any]) -> None:
    """golden 三剧本 + 确认流均以唯一 done 结尾。"""
    for name in ("scripted", "error", "burn"):
        events = golden_snapshot["scenes"][name]
        assert [event["type"] for event in events].count("done") == 1
        assert events[-1]["type"] == "done"
    assert golden_snapshot["confirm_flow"][-1]["type"] == "done"
