"""wire DTO：TS 线上响应形状映射助手（A0.3/A0.8/B3-6 口径）。

本模块的「DTO」指的是 host HTTP 响应的 TS 形状映射（ProjectRow/SessionRow/
ChatMessage/MemoryItem/...），不是 core 内部行模型（store 行类）也不是
wire 事件（见 wire.py）。SessionRow 固定补 ``kind:'chat'`` 等扩展字段（B3-6）；
记忆维度缺省（importance/confidence 固定值）为三处有意偏离之一（B3-13）。
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from delta_agent_langgraph_core.memory.store import MemoryEntry
from delta_agent_langgraph_core.session.store import MessageRow, ProjectRow, SessionRow
from delta_agent_langgraph_core.skills.loader import SkillDef
from delta_agent_langgraph_shared import Message, ToolCall

__all__ = [
    "TOOL_RESULT_INLINE_HEAD",
    "TOOL_RESULT_INLINE_LIMIT",
    "chat_message",
    "memory_item",
    "message_page_payload",
    "project_row",
    "run_summaries_payload",
    "run_timeline_payload",
    "session_row",
    "skill_view",
    "summarize_tool_item",
    "to_epoch_ms",
]

TOOL_RESULT_INLINE_LIMIT = 4000
"""tool 消息随页传输上限（超出摘要化，TS AC-53-4 同口径）。"""

TOOL_RESULT_INLINE_HEAD = 1200
"""摘要化保留头部字符数。"""


def to_epoch_ms(value: str | None) -> int | None:
    """ISO-8601 → epoch ms（TS 数值口径；None 透传）。"""
    if value is None:
        return None
    try:
        return int(datetime.fromisoformat(value).timestamp() * 1000)
    except (TypeError, ValueError):
        return None


def project_row(row: ProjectRow, *, session_count: int = 0) -> dict[str, Any]:
    """ProjectRow → TS ProjectRow（session_count 只计未删会话）。"""
    return {
        "id": row.id,
        "name": row.name,
        "root_path": row.root_path,
        "created_at": row.created_at,
        "session_count": session_count,
    }


def session_row(row: SessionRow) -> dict[str, Any]:
    """SessionRow → TS SessionRow（B3-6：固定补 kind='chat' 与空扩展字段）。"""
    return {
        "id": row.id,
        "project_id": row.project_id,
        "title": row.title,
        "mode": row.mode,
        "model": row.model,
        "status": row.status,
        "created_at": row.created_at,
        "updated_at": row.updated_at,
        "worktree_path": None,
        "worktree_branch": None,
        "expert": None,
        "expert_type": None,
        "external_id": None,
        "external_agent": None,
        "kind": "chat",
        "role_label": None,
        "task_id": None,
    }


def tool_call_entry(call: ToolCall) -> dict[str, Any]:
    """core ToolCall → TS ToolCall（arguments → argsJson；解析成功附 args）。"""
    entry: dict[str, Any] = {"id": call.id, "name": call.name, "argsJson": call.arguments}
    try:
        parsed = json.loads(call.arguments) if call.arguments else None
        if isinstance(parsed, dict):
            entry["args"] = parsed
    except (TypeError, ValueError):
        pass
    return entry


def chat_message(message: Message, *, seq: int | None = None) -> dict[str, Any]:
    """core Message → TS ChatMessage（toolCalls 元素为 {id,name,argsJson}，B3-6）。"""
    payload: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.tool_calls:
        payload["toolCalls"] = [tool_call_entry(call) for call in message.tool_calls]
    if message.tool_call_id:
        payload["toolCallId"] = message.tool_call_id
    return payload


def summarize_tool_item(item: dict[str, Any]) -> dict[str, Any]:
    """分页项摘要化（role=tool 且 content 超限 → 截头 + contentTruncated/contentLength）。"""
    message = item["message"]
    if message["role"] != "tool" or len(message["content"]) <= TOOL_RESULT_INLINE_LIMIT:
        return item
    summarized = dict(message)
    summarized["content"] = (
        f"{message['content'][:TOOL_RESULT_INLINE_HEAD]}"
        f"\n…[已摘要化：完整输出共 {len(message['content'])} 字符，工具卡内可加载全文]"
    )
    summarized["contentTruncated"] = True
    summarized["contentLength"] = len(message["content"])
    return {"seq": item["seq"], "message": summarized}


def message_page_payload(
    items: list[dict[str, Any]], *, has_more: bool, next_before: int | None
) -> dict[str, Any]:
    """消息分页响应（seq 展平 + tool 摘要化）。"""
    return {
        "messages": [summarize_tool_item(item) for item in items],
        "has_more": has_more,
        "next_before": next_before,
    }


def message_row_with_seq(row: MessageRow) -> dict[str, Any]:
    """MessageRow → {seq, message} 分页项。"""
    return {"seq": row.seq, "message": chat_message(row.message)}


def run_summaries_payload(summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """runs 切分结果（core/runs.py 已按 TS RunSummary 字段产出，透传）。"""
    return summaries


def run_timeline_payload(timeline: dict[str, Any] | None) -> dict[str, Any] | None:
    """runs 时间线（透传；None → 路由层 404）。"""
    return timeline


def memory_item(entry: MemoryEntry, *, score: float | None = None) -> dict[str, Any]:
    """MemoryEntry → TS MemoryItem（A0.8 映射；scope='__user__' → 'user'）。"""
    item: dict[str, Any] = {
        "id": entry.id,
        "scope": "user" if entry.project_id == "__user__" else entry.project_id,
        "kind": entry.layer,
        "content": entry.content,
        "keywords": ",".join(entry.keywords),
        "importance": 0.5,  # A0.8 有意偏离：本版无此维度，固定值
        "confidence": 0.8,  # A0.8 有意偏离：本版无此维度，固定值
        "access_count": entry.access_count,
        "last_access_at": to_epoch_ms(entry.last_accessed_at),
        "source": None,
        "status": "confirmed",
        "superseded_by": None,
        "created_at": to_epoch_ms(entry.created_at) or 0,
        "deleted_at": to_epoch_ms(entry.deleted_at),
    }
    if score is not None:
        item["score"] = score
    return item


def skill_view(skill: SkillDef, *, shadowing: str | None = None) -> dict[str, Any]:
    """SkillDef → 面板视图（triggers/toolsAllowlist/body 全量字段）。"""
    view: dict[str, Any] = {
        "name": skill.name,
        "description": skill.description,
        "triggers": list(skill.triggers),
        "toolsAllowlist": list(skill.tools_allowlist),
        "layer": skill.source,
        "dir": str(skill.path.parent),
        "references": [],
        "body": skill.body,
    }
    if shadowing:
        view["shadowing"] = shadowing
    return view
