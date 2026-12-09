"""T04 验收②：确认流 order / 幂等 / 拒绝 / 编辑复验 / headless ask_user。"""

from __future__ import annotations

import os
from typing import Any

from langgraph.types import Command

from delta_agent_langgraph_core.graph import BridgeContext, initial_state
from delta_agent_langgraph_core.tools.base import ConfirmResult
from delta_agent_langgraph_core.tools.builtin.ask_user import AskUserTool
from delta_agent_langgraph_core.tools.permissions import PermissionGateway

from ._helpers import StubTool, build_graph, collect_dumps, collect_events


async def _first_run(app: Any, config: dict[str, Any], ctx: BridgeContext) -> list[dict[str, Any]]:
    """首轮运行：停在 confirm。"""
    stream = app.astream(
        initial_state("写 a.txt"),
        config=config,
        stream_mode=["messages", "custom", "updates"],
        version="v2",
    )
    return await collect_dumps(stream, ctx)


async def test_confirm_flow_order_and_no_duplicate_start() -> None:
    """tool_call_start → confirm_request → resume → tool_result；恢复后 start 不重复。"""
    counter: dict[str, int] = {}
    app, config, _ = build_graph(
        tools=[StubTool(name="write_file", danger="confirm", counter=counter)],
        gateway=PermissionGateway(),
        thread_id="confirm-ok",
    )
    os.environ["DELTA_FAKE_TOOL"] = "write_file"
    try:
        ctx = BridgeContext()
        first = await _first_run(app, config, ctx)
        assert [event["type"] for event in first] == ["tool_call_start", "confirm_request"]
        assert first[1]["request"]["tool"] == "write_file"

        snapshot = await app.aget_state(config)
        assert snapshot.next == ("confirm",)

        stream = app.astream(
            Command(resume=[ConfirmResult(approved=True)]),
            config=config,
            stream_mode=["messages", "custom", "updates"],
            version="v2",
        )
        rest = await collect_dumps(stream, ctx)
        assert "tool_call_start" not in [event["type"] for event in rest]
        assert rest[0]["type"] == "tool_result"
        assert rest[0]["result"]["ok"] is True
        assert counter["n"] == 1

        all_types = [event["type"] for event in first + rest]
        assert all_types.index("tool_call_start") < all_types.index("confirm_request")
        assert all_types.index("confirm_request") < all_types.index("tool_result")
        assert all_types[-1] == "done" and all_types.count("done") == 1
    finally:
        os.environ.pop("DELTA_FAKE_TOOL", None)


async def test_confirm_reject_produces_rejected_by_user() -> None:
    """拒绝 → tool_result(ok=False, error=rejected_by_user)，工具不执行。"""
    counter: dict[str, int] = {}
    app, config, _ = build_graph(
        tools=[StubTool(name="write_file", danger="confirm", counter=counter)],
        thread_id="confirm-reject",
    )
    os.environ["DELTA_FAKE_TOOL"] = "write_file"
    try:
        ctx = BridgeContext()
        await _first_run(app, config, ctx)
        stream = app.astream(
            Command(resume=[ConfirmResult(approved=False)]),
            config=config,
            stream_mode=["messages", "custom", "updates"],
            version="v2",
        )
        rest = await collect_dumps(stream, ctx)
        result = next(event["result"] for event in rest if event["type"] == "tool_result")
        assert result["ok"] is False
        assert result["error"] == "rejected_by_user"
        assert counter.get("n", 0) == 0
    finally:
        os.environ.pop("DELTA_FAKE_TOOL", None)


async def test_confirm_edited_args_missing_required_is_invalid_args() -> None:
    """编辑后 args 缺 required → tools 节点产出 invalid_args。"""
    app, config, _ = build_graph(
        tools=[StubTool(name="write_file", danger="confirm")],
        thread_id="confirm-edit",
    )
    os.environ["DELTA_FAKE_TOOL"] = "write_file"
    try:
        ctx = BridgeContext()
        await _first_run(app, config, ctx)
        stream = app.astream(
            Command(resume=[ConfirmResult(approved=True, args={"wrong": "key"})]),
            config=config,
            stream_mode=["messages", "custom", "updates"],
            version="v2",
        )
        rest = await collect_dumps(stream, ctx)
        result = next(event["result"] for event in rest if event["type"] == "tool_result")
        assert result["ok"] is False
        assert result["error"] == "invalid_args"
    finally:
        os.environ.pop("DELTA_FAKE_TOOL", None)


async def test_ask_user_headless_never_confirm_request() -> None:
    """D-3：ask_user 不进 confirm；headless 下工具返回 fail 错误。"""
    app, config, _ = build_graph(
        tools=[AskUserTool()],
        thread_id="ask-headless",
    )
    os.environ["DELTA_FAKE_TOOL"] = "ask_user"
    os.environ["DELTA_FAKE_TOOL_ARGS"] = '{"question":"?"}'
    try:
        events = await collect_events(
            app.astream(
                initial_state("提问"),
                config=config,
                stream_mode=["messages", "custom", "updates"],
                version="v2",
            )
        )
        types = [event.type for event in events]
        assert "confirm_request" not in types
        ask_results = [
            event.result
            for event in events
            if event.type == "tool_result" and event.result is not None
        ]
        assert ask_results
        assert all(result.ok is False for result in ask_results)
    finally:
        os.environ.pop("DELTA_FAKE_TOOL", None)
        os.environ.pop("DELTA_FAKE_TOOL_ARGS", None)
