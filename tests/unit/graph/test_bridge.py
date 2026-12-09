"""T04：EventBridge 流翻译 / interrupt 合成 / 取消合成（§2.6）。"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, AIMessageChunk

from delta_agent_langgraph_core.graph.bridge import BridgeContext, EventBridge
from delta_agent_langgraph_shared import UsageSummary


async def _stream(parts: list[dict[str, Any]]):
    """把列表转成 AsyncIterator。"""
    for part in parts:
        yield part


async def test_messages_stream_only_llm_node_text() -> None:
    """只翻译 llm 节点的 AIMessageChunk 文本，跳过其它节点/完整 AIMessage。"""
    ctx = BridgeContext()
    parts = [
        {"type": "custom", "ns": [], "data": {"type": "turn", "turn": 3}},
        {
            "type": "messages",
            "ns": [],
            "data": (AIMessageChunk(content="hello"), {"langgraph_node": "llm"}),
        },
        {
            "type": "messages",
            "ns": [],
            "data": (AIMessageChunk(content="ignored"), {"langgraph_node": "compact"}),
        },
        {
            "type": "messages",
            "ns": [],
            "data": (AIMessage(content="full"), {"langgraph_node": "llm"}),
        },
    ]
    events = [event async for event in EventBridge.translate(_stream(parts), ctx=ctx)]
    assert len(events) == 1
    assert events[0].type == "text_delta"
    assert events[0].text == "hello"
    assert events[0].turn == 3


async def test_custom_internal_markers_do_not_leak() -> None:
    """turn/usage 内部标记被消费，不产出 AgentEvent。"""
    ctx = BridgeContext()
    parts = [
        {"type": "custom", "ns": [], "data": {"type": "turn", "turn": 1}},
        {
            "type": "custom",
            "ns": [],
            "data": {
                "type": "usage",
                "turn": 1,
                "usage": {"inputTokens": 10, "outputTokens": 5, "cost": 0.0},
            },
        },
    ]
    events = [event async for event in EventBridge.translate(_stream(parts), ctx=ctx)]
    assert events == []
    assert ctx.current_turn == 1
    assert ctx.usage.input_tokens == 10
    assert ctx.usage.output_tokens == 5


async def test_interrupt_synthesizes_confirm_request_but_skips_ask_user() -> None:
    """__interrupt__ → confirm_request ×k；ask_user 不复用（D-3）。"""
    ctx = BridgeContext()
    ctx.current_turn = 2
    part = {
        "type": "updates",
        "ns": [],
        "data": {
            "__interrupt__": [
                {
                    "value": {
                        "kind": "delta_confirm",
                        "requests": [
                            {
                                "id": "r1",
                                "tool": "write_file",
                                "args": {"path": "a.txt"},
                                "reason": "高危",
                            },
                            {
                                "id": "r2",
                                "tool": "ask_user",
                                "args": {"question": "?"},
                                "reason": "提问",
                            },
                        ],
                    }
                }
            ]
        },
    }
    events = [
        event async for event in EventBridge.translate(_stream([part]), ctx=ctx)
    ]
    assert len(events) == 1
    assert events[0].type == "confirm_request"
    assert events[0].request.tool == "write_file"
    assert events[0].turn == 2


def test_synthesize_cancel_sequence() -> None:
    """取消合成：text_delta → usage_summary → done，不吞取消（由调用方重抛）。"""
    usage = UsageSummary(input_tokens=7, output_tokens=3, cost=0.0)
    events = EventBridge.synthesize_cancel(turn=2, usage=usage)
    assert [event.type for event in events] == [
        "text_delta",
        "usage_summary",
        "done",
    ]
    assert events[0].text == "运行已被用户取消"
    assert events[1].usage == usage
    assert events[2].usage == usage
    assert all(event.turn == 2 for event in events)
