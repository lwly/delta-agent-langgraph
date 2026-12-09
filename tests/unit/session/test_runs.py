"""runs 切分/summary/timeline 口径单测（M4/T10-3 验收③，A0.7 对齐 TS）。"""

from __future__ import annotations

import json
from pathlib import Path

from delta_agent_langgraph_core.session.runs import (
    build_run_summaries,
    build_run_timeline,
    split_task_rows,
)
from delta_agent_langgraph_core.session.store import MessageRow, SessionStore
from delta_agent_langgraph_shared import Message, ToolCall


def _row(seq: int, message: Message, at: str = "2026-12-09T00:00:00+00:00") -> MessageRow:
    return MessageRow(seq=seq, message=message, created_at=at)


def _rows_fixture() -> list[MessageRow]:
    return [
        _row(1, Message(role="user", content="第一个任务的开头说明")),
        _row(2, Message(role="assistant", content="", tool_calls=[
            ToolCall(id="c1", name="read_file", arguments='{"path":"a.txt"}'),
        ]), "2026-12-09T00:00:01+00:00"),
        _row(3, Message(role="tool", content="a.txt 内容", tool_call_id="c1"),
             "2026-12-09T00:00:02+00:00"),
        _row(4, Message(role="assistant", content="完成第一件事"),
             "2026-12-09T00:00:03+00:00"),
        _row(5, Message(role="user", content="第二个任务"), "2026-12-09T00:00:04+00:00"),
        _row(6, Message(role="assistant", content="直接回答"),
             "2026-12-09T00:00:05+00:00"),
        _row(7, Message(role="tool", content='{"ok":false}', tool_call_id="orphan"),
             "2026-12-09T00:00:06+00:00"),
    ]


def test_split_task_rows() -> None:
    spans = split_task_rows(_rows_fixture())
    assert [span.user_text for span in spans] == ["第一个任务的开头说明", "第二个任务"]
    assert [len(span.rows) for span in spans] == [4, 3]


def test_build_run_summaries_fields() -> None:
    rows = _rows_fixture()
    summaries = build_run_summaries(rows)
    first = summaries[0]
    assert first["index"] == 0
    assert first["startedAt"] == "2026-12-09T00:00:00+00:00"
    assert first["endedAt"] == "2026-12-09T00:00:03+00:00"
    assert first["userPreview"] == "第一个任务的开头说明"
    assert first["messages"] == 4 and first["toolCalls"] == 1
    assert first["afterIndex"] == 0
    assert summaries[1]["afterIndex"] == 4 and summaries[1]["messages"] == 3
    # userPreview 前 80 字截断
    long_text = "长" * 100
    summaries = build_run_summaries([_row(1, Message(role="user", content=long_text))])
    assert summaries[0]["userPreview"] == "长" * 80


def test_build_run_timeline_pairing_and_orphan() -> None:
    rows = _rows_fixture()
    timeline = build_run_timeline(rows, 0)
    assert timeline is not None
    steps = timeline["steps"]
    assert steps[0] == {
        "type": "user", "at": "2026-12-09T00:00:00+00:00",
        "text": "第一个任务的开头说明",
    }
    tool_step = steps[1]
    assert tool_step["type"] == "tool_call" and tool_step["name"] == "read_file"
    assert tool_step["argsJson"] == '{"path":"a.txt"}'
    assert tool_step["result"] == {
        "ok": True, "content": "a.txt 内容", "at": "2026-12-09T00:00:02+00:00",
    }
    # run 1：孤立 tool 行自成一个 name='tool' 步骤；JSON ok:false → ok=False
    timeline2 = build_run_timeline(rows, 1)
    tool_only = [s for s in timeline2["steps"] if s.get("name") == "tool"]
    assert len(tool_only) == 1 and tool_only[0]["result"]["ok"] is False


def test_timeline_run_index_out_of_range() -> None:
    assert build_run_timeline(_rows_fixture(), 5) is None


async def test_runs_from_real_store(tmp_path: Path) -> None:
    """真实落库链路（user/assistant/tool 行 + created_at）切分口径一致。"""
    store = await SessionStore.create(tmp_path / "agent.db")
    try:
        project = await store.create_project("p", "/tmp/p")
        session = await store.create_session(project.id)
        await store.append_message(session.id, Message(role="user", content="任务一"))
        await store.append_message(session.id, Message(role="assistant", content="回答"))
        await store.append_message(session.id, Message(role="user", content="任务二"))
        rows = await store.list_messages_detailed(session.id)
        summaries = build_run_summaries(rows)
        assert [s["userPreview"] for s in summaries] == ["任务一", "任务二"]
        assert summaries[0]["afterIndex"] == 0 and summaries[1]["afterIndex"] == 2
        # JSON 工具内容 ok 判定（落库 Observation 文本 → 恒 true 的有意偏离知悉项）
        await store.append_message(
            session.id,
            Message(role="tool", content=json.dumps({"ok": True}), tool_call_id="x"),
        )
        rows = await store.list_messages_detailed(session.id)
        timeline = build_run_timeline(rows, 1)
        assert timeline is not None
    finally:
        await store.close()
