"""wire DTO 单测（M4/T10-4：A0.3/A0.8/B3-6/B3-13 形状契约）。"""

from __future__ import annotations

from datetime import UTC, datetime

from delta_agent_langgraph_core.memory.store import MemoryEntry
from delta_agent_langgraph_core.session.store import ProjectRow, SessionRow
from delta_agent_langgraph_core.skills.loader import SkillDef
from delta_agent_langgraph_host.dto import (
    TOOL_RESULT_INLINE_HEAD,
    TOOL_RESULT_INLINE_LIMIT,
    chat_message,
    memory_item,
    message_page_payload,
    project_row,
    session_row,
    skill_view,
    summarize_tool_item,
    to_epoch_ms,
)
from delta_agent_langgraph_shared import Message, ToolCall


def _ms(value: str) -> int:
    return int(datetime.fromisoformat(value).replace(tzinfo=UTC).timestamp() * 1000)


def test_to_epoch_ms() -> None:
    """ISO-8601 → epoch ms；None/非法值透传。"""
    stamp = "2026-12-09T00:00:00+00:00"
    assert to_epoch_ms(stamp) == _ms(stamp)
    assert to_epoch_ms(None) is None
    assert to_epoch_ms("not-a-date") is None


def test_project_row() -> None:
    row = ProjectRow(id="p1", name="demo", root_path="/tmp/demo",
                     created_at="2026-12-09T00:00:00+00:00")
    assert project_row(row, session_count=3) == {
        "id": "p1", "name": "demo", "root_path": "/tmp/demo",
        "created_at": "2026-12-09T00:00:00+00:00", "session_count": 3,
    }


def test_session_row_fixed_extension_fields() -> None:
    """B3-6：SessionRow 固定补 kind='chat' 与空扩展字段（TS SessionRow 全字段）。"""
    row = SessionRow(
        id="s1", project_id="p1", title="t", mode="react", model="fake",
        status="idle", created_at="2026-12-09T00:00:00+00:00",
        updated_at="2026-12-09T00:00:00+00:00",
    )
    view = session_row(row)
    assert view["kind"] == "chat"
    for key in ("worktree_path", "worktree_branch", "expert", "expert_type",
                "external_id", "external_agent", "role_label", "task_id"):
        assert view[key] is None


def test_chat_message_tool_calls_args_json() -> None:
    """B3-6：toolCalls 元素为 {id,name,argsJson}(+args)；toolCallId 透传。"""
    message = Message(
        role="assistant", content="",
        tool_calls=[ToolCall(id="c1", name="read_file", arguments='{"path":"a.txt"}')],
    )
    view = chat_message(message)
    assert view["toolCalls"] == [{
        "id": "c1", "name": "read_file",
        "argsJson": '{"path":"a.txt"}', "args": {"path": "a.txt"},
    }]
    assert "toolCallId" not in view
    tool = Message(role="tool", content="正文", tool_call_id="c1")
    assert chat_message(tool)["toolCallId"] == "c1"
    # 纯文本消息：无 toolCalls 键
    assert "toolCalls" not in chat_message(Message(role="user", content="hi"))


def test_summarize_tool_item_thresholds() -> None:
    """tool 消息 4000 超限摘要化保留 1200 头 + contentTruncated/contentLength；其余原样。"""
    assert TOOL_RESULT_INLINE_LIMIT == 4000 and TOOL_RESULT_INLINE_HEAD == 1200
    normal = {"seq": 1, "message": {"role": "tool", "content": "短输出"}}
    assert summarize_tool_item(normal) is normal
    big = {"seq": 2, "message": {"role": "tool", "content": "长" * 5000}}
    summarized = summarize_tool_item(big)
    content = summarized["message"]["content"]
    assert summarized is not big
    assert content.startswith("长" * 100)  # 头部 1200 字保留
    assert "5000" in content and "已摘要化" in content
    assert summarized["message"]["contentTruncated"] is True
    assert summarized["message"]["contentLength"] == 5000
    # 非 tool 角色不摘要化
    assistant_big = {"seq": 3, "message": {"role": "assistant", "content": "长" * 5000}}
    assert summarize_tool_item(assistant_big) is assistant_big


def test_message_page_payload() -> None:
    items = [{"seq": 1, "message": {"role": "user", "content": "a"}}]
    payload = message_page_payload(items, has_more=True, next_before=1)
    assert payload == {
        "messages": items, "has_more": True, "next_before": 1,
    }


def test_memory_item_mapping() -> None:
    """A0.8 映射 + B3-13 有意偏离：importance=0.5 / confidence=0.8 固定值。"""
    entry = MemoryEntry(
        id="m1", project_id="__user__", layer="l1", content="用户偏好中文",
        keywords=["中文"], score=0.0, access_count=2,
        created_at="2026-12-09T00:00:00+00:00", updated_at="2026-12-09T00:00:00+00:00",
        last_accessed_at="2026-12-09T01:00:00+00:00",
    )
    view = memory_item(entry)
    assert view["scope"] == "user"  # USER_SCOPE → 'user'
    assert view["kind"] == "l1"
    assert view["keywords"] == "中文"
    assert view["importance"] == 0.5 and view["confidence"] == 0.8
    assert view["status"] == "confirmed" and view["source"] is None
    assert view["created_at"] == _ms(entry.created_at)
    assert view["last_access_at"] == _ms(entry.last_accessed_at)
    assert view["deleted_at"] is None
    assert "score" not in view
    # 项目 scope 原样；score 附带
    entry2 = MemoryEntry(
        id="m2", project_id="p1", layer="l2", content="x", keywords=[], score=0.0,
        access_count=0, created_at="2026-12-09T00:00:00+00:00",
        updated_at="2026-12-09T00:00:00+00:00", last_accessed_at=None,
    )
    assert memory_item(entry2, score=1.5)["scope"] == "p1"
    assert memory_item(entry2, score=1.5)["score"] == 1.5


def test_skill_view_full_fields(tmp_path) -> None:
    skill_path = tmp_path / "alpha" / "SKILL.md"
    skill_path.parent.mkdir(parents=True)
    skill = SkillDef(
        name="alpha", description="示例", body="正文", path=skill_path,
        source="user", triggers=["部署", "deploy"], tools_allowlist=["run_command"],
    )
    view = skill_view(skill)
    assert view["triggers"] == ["部署", "deploy"]
    assert view["toolsAllowlist"] == ["run_command"]
    assert view["layer"] == "user" and view["body"] == "正文"
    assert view["references"] == [] and view["dir"] == str(tmp_path / "alpha")
    assert "shadowing" not in view
    assert skill_view(skill, shadowing="user")["shadowing"] == "user"
