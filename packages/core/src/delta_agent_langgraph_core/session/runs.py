"""runs —— 会话回放切分与时间线（M4/T10-3，P1-08 / F-23）。

本模块的「任务时间线」指的是按 user 消息切分的回放视图（host GET /runs 与
CLI replay 共用），不是 tasks 表计划节点（那是 M3 模式图产品记录，见
session/tasks.py）。落库消息永不修改，切分是纯只读投影。

有意偏离（B3-13 显式标注）：timeline 的 tool step ``ok`` 判定按 TS 口径尝试
JSON 解析 ``content.ok``——本版 tool 落库 content 为 Observation 文本（非 JSON），
解析失败恒 ``ok=true``（差异知悉项，接受）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .store import MessageRow


@dataclass
class TaskSpan:
    """一个任务段：一条 user 消息开启，收纳其后 assistant/tool 消息。"""

    rows: list[MessageRow]

    @property
    def user_text(self) -> str:
        """开启本段的消息文本（首条恒为 user）。"""
        return self.rows[0].message.content

    @property
    def started_at(self) -> str:
        return self.rows[0].created_at

    @property
    def ended_at(self) -> str:
        return self.rows[-1].created_at


def split_task_rows(rows: list[MessageRow]) -> list[TaskSpan]:
    """按 user 行切分任务边界（与旧版 replay split_tasks 同口径）。

    无 user 开头的游离消息（不属任何任务）不产生段落，也不计入前段。
    """
    spans: list[TaskSpan] = []
    current: TaskSpan | None = None
    for row in rows:
        if row.message.role == "user":
            current = TaskSpan(rows=[row])
            spans.append(current)
        elif current is not None:
            current.rows.append(row)
    return spans


def build_run_summaries(rows: list[MessageRow]) -> list[dict[str, Any]]:
    """RunSummary 列表（字段逐一对齐 TS RunSummary，camelCase 线上口径）。

    - ``userPreview``：用户输入前 80 字；
    - ``messages``：本段消息条数（含开启的 user 行）；
    - ``toolCalls``：assistant 行携带的 tool_calls 总数；
    - ``afterIndex``：首条 user 行在全量消息数组的下标（前端「从此重跑」入口；
      本版无 fork → 仍照实下发）。
    """
    summaries: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for row_idx, row in enumerate(rows):
        message = row.message
        if message.role == "user":
            current = {
                "index": len(summaries),
                "startedAt": row.created_at,
                "endedAt": row.created_at,
                "userPreview": message.content[:80],
                "messages": 1,
                "toolCalls": 0,
                "afterIndex": row_idx,
            }
            summaries.append(current)
            continue
        if current is None:
            continue
        current["endedAt"] = row.created_at
        current["messages"] = int(current["messages"]) + 1
        current["toolCalls"] = int(current["toolCalls"]) + len(message.tool_calls or [])
    return summaries


def build_run_timeline(rows: list[MessageRow], run_index: int) -> dict[str, Any] | None:
    """单次任务时间线（三类 step + toolCallId 配对，口径对齐 TS getRunTimeline）。

    tool 行按 ``toolCallId`` 配对进对应 tool_call step；配不上则自成一个
    ``name='tool'`` 步骤。run_index 越界返回 None（HTTP 404）。
    """
    spans = split_task_rows(rows)
    if run_index < 0 or run_index >= len(spans):
        return None
    span = spans[run_index]
    steps: list[dict[str, Any]] = []
    pending_calls: dict[str, dict[str, Any]] = {}
    for row in span.rows:
        message = row.message
        if message.role == "user":
            steps.append({"type": "user", "at": row.created_at, "text": message.content})
        elif message.role == "assistant":
            if message.content.strip():
                steps.append(
                    {"type": "assistant", "at": row.created_at, "text": message.content}
                )
            for call in message.tool_calls or []:
                step: dict[str, Any] = {
                    "type": "tool_call",
                    "at": row.created_at,
                    "name": call.name,
                    "argsJson": call.arguments,
                }
                steps.append(step)
                pending_calls[call.id] = step
        elif message.role == "tool":
            call = pending_calls.get(message.tool_call_id or "") if message.tool_call_id else None
            payload = {"ok": True, "content": message.content, "at": row.created_at}
            # TS 口径：尝试 JSON 解析 content.ok（配对与孤立行同口径）；
            # 本版落库为 Observation 文本 → 解析失败恒 True（B3-13 有意偏离）
            try:
                parsed = json.loads(message.content)
                if isinstance(parsed, dict):
                    payload["ok"] = parsed.get("ok") is not False
            except (TypeError, ValueError):
                pass
            if call is not None:
                call["result"] = payload
            else:
                steps.append(
                    {
                        "type": "tool_call",
                        "at": row.created_at,
                        "name": "tool",
                        "argsJson": "",
                        "result": payload,
                    }
                )
    return {
        "index": run_index,
        "startedAt": span.started_at,
        "endedAt": span.ended_at,
        "steps": steps,
    }


__all__ = ["TaskSpan", "build_run_summaries", "build_run_timeline", "split_task_rows"]
