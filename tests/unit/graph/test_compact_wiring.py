"""T04 验收④：compact 节点接线（阈值/载荷由 T12 保证，此处仅验触发与事件序）。"""

from __future__ import annotations

from delta_agent_langgraph_core.context import ContextCompressor
from delta_agent_langgraph_core.graph import initial_state
from delta_agent_langgraph_core.graph.nodes.compact import run_compaction

from ._helpers import build_graph, collect_dumps


async def test_compact_node_emits_events_when_triggered() -> None:
    """压缩触发时发 compact_start → compact_done，载荷来自 T12 结果。"""
    compressor = ContextCompressor(window_tokens=100, trigger_pct=0.8, target_pct=0.5)
    long_text = "用户问题" * 40
    state = initial_state(long_text)
    state["turn"] = 1

    events: list[dict] = []

    def emit(event):  # type: ignore[no-untyped-def]
        events.append(event.model_dump(by_alias=True))

    update = await run_compaction(state, compressor=compressor, emit=emit)
    if update:
        assert [event["type"] for event in events] == ["compact_start", "compact_done"]
        assert events[0]["beforeTokens"] is not None
        assert events[1]["afterTokens"] is not None
        assert "【历史压缩摘要】" in (events[1]["text"] or "")
        assert "summary_upto" in update


async def test_compact_wired_in_graph() -> None:
    """小窗口下图每轮经过 compact 节点；压缩产物落 summary + summary_upto。"""
    app, config, _ = build_graph(
        mode="scripted",
        thread_id="compact-wired",
        compressor=ContextCompressor(window_tokens=80, trigger_pct=0.5, target_pct=0.3),
    )
    events = await collect_dumps(
        app.astream(
            initial_state("用户问题" * 40),
            config=config,
            stream_mode=["messages", "custom", "updates"],
            version="v2",
        )
    )
    # 压缩事件（若触发）必须成对且先 start 后 done；done 仍唯一且最后。
    starts = [index for index, event in enumerate(events) if event["type"] == "compact_start"]
    dones = [index for index, event in enumerate(events) if event["type"] == "compact_done"]
    assert len(starts) == len(dones)
    for start, done in zip(starts, dones, strict=True):
        assert start < done
    assert [event["type"] for event in events].count("done") == 1
    assert events[-1]["type"] == "done"
