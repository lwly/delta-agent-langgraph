"""WireAdapter：core 内部 AgentEvent → TS 线上 HubEvent 整形（Q7 单点适配层）。

本模块的「线上事件」指的是 TS 版 ``AgentEvent``/HubEvent 形状（Vue chat store
消费），不是 core 内部 11 类 ``AgentEvent``（shared/events.py，红线 1 不动）。
16 项字段差异（docs/tasks-t10-m4.md A0.5 表）全部在本模块调和，wire 整形
只允许存在于本文件（与「桥接层单点」同纪律）。
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any

from delta_agent_langgraph_shared import AgentEvent, UsageSummary

__all__ = ["WireAdapter", "budget_exhausted_summary", "usage_to_ts"]

#: budget_exhausted 的 summary 文案（对齐 TS BudgetState.summarize('stop') 首句；
#: 本版 Usage 无 cost 维度，A5-3 裁决只展示 token 触发态）。
_BUDGET_EXHAUSTED_TEXT = "预算耗尽，任务已安全停止。"


def usage_to_ts(usage: UsageSummary | None) -> dict[str, Any]:
    """UsageSummary → TS Usage（cost 字段名 cost → costUsd）。"""
    usage = usage or UsageSummary(input_tokens=0, output_tokens=0, cost=0.0)
    return {
        "inputTokens": usage.input_tokens,
        "outputTokens": usage.output_tokens,
        "costUsd": usage.cost,
    }


def budget_exhausted_summary() -> str:
    """budget_exhausted 事件的 summary 文案。"""
    return _BUDGET_EXHAUSTED_TEXT


class WireAdapter:
    """单次 run 段的事件整形器（send / continue_run 各自新建实例）。"""

    def __init__(self, *, mode_run: bool = False) -> None:
        self._call_book: dict[str, dict[str, Any]] = {}
        self._last_turn: int | None = None
        self._last_was_confirm = False
        self._confirm_seq = 0
        self._mode_run = mode_run
        self._agents: set[str] = set()

    @property
    def agent_count(self) -> int:
        """本次 run 段观测到的子图 agent 标签数（done.subagents 口径，A5-8）。"""
        return len(self._agents)

    async def translate(self, events: AsyncIterator[AgentEvent]) -> AsyncIterator[dict[str, Any]]:
        """逐事件整形为 TS HubEvent dict（A0.5 表 16 规则）。"""
        async for event in events:
            for wire_event in self.translate_one(event):
                yield wire_event

    def translate_one(self, event: AgentEvent) -> list[dict[str, Any]]:
        """单事件整形（可能拆分为多条，如 budget_warning → alert + exhausted）。"""
        # 规则 16：agent 字段线上丢弃（Vue 无消费），仅用于 subagents 计数。
        agent = getattr(event, "agent", None)
        if agent:
            self._agents.add(str(agent))

        out: list[dict[str, Any]] = []
        # 规则 1：turn 变化 → 合成 turn_start（Vue 忽略，仅对齐线上序）。
        if event.turn is not None and event.turn != self._last_turn:
            out.append({"type": "turn_start", "turn": event.turn})
            self._last_turn = event.turn
        self._confirm_seq_reset_if_new_batch(event.type)

        kind = event.type
        if kind == "text_delta":
            # 规则 2：去 turn。
            out.append({"type": "text_delta", "text": event.text or ""})
        elif kind == "thinking_delta":
            # 规则 3：去 turn。
            out.append({"type": "thinking_delta", "text": event.text or ""})
        elif kind == "tool_call_start":
            out.append(self._map_tool_call_start(event))
        elif kind == "tool_result":
            out.append(self._map_tool_result(event))
        elif kind == "confirm_request":
            # 规则 6：去 turn；request 四字段同形。
            request = event.request
            if request is not None:
                out.append(
                    {
                        "type": "confirm_request",
                        "request": {
                            "id": request.id,
                            "tool": request.tool,
                            "args": request.args,
                            "reason": request.reason,
                        },
                    }
                )
        elif kind == "budget_warning":
            # 规则 7：budget_warning → budget_alert(+budget_exhausted) 拆分。
            out.extend(self._map_budget(event))
        elif kind == "compact_start":
            # 规则 8：载荷丢弃。
            out.append({"type": "compact_start"})
        elif kind == "compact_done":
            # 规则 9：只保留 beforeTokens/afterTokens。
            out.append(
                {
                    "type": "compact_done",
                    "beforeTokens": event.before_tokens or 0,
                    "afterTokens": event.after_tokens or 0,
                }
            )
        elif kind == "usage_summary":
            # 规则 10：type 改名 usage + cost → costUsd。
            out.append({"type": "usage", "usage": usage_to_ts(event.usage)})
        elif kind == "error":
            # 规则 11：嵌套 error 载荷拍平；retriable 无对应丢弃。
            error = event.error
            message = error.message if error is not None else "unknown error"
            fatal = bool(error.fatal) if error is not None else False
            out.append({"type": "error", "message": message, "fatal": fatal})
        elif kind == "done":
            # 规则 12：去 turn；mode 图收尾附 subagents（A5-8），react 不带。
            done: dict[str, Any] = {"type": "done", "usage": usage_to_ts(event.usage)}
            if self._mode_run and self._agents:
                done["subagents"] = len(self._agents)
            out.append(done)
        # 未识别类型：丢弃（core 11 类已穷举，防御性兜底）。
        return out

    def confirm_index(self, event_type: str) -> int:
        """当前确认批内的序号（连续 confirm_request 递增；新批归零）。"""
        if event_type == "confirm_request":
            index = self._confirm_seq
            self._confirm_seq += 1
            return index
        return -1

    def _confirm_seq_reset_if_new_batch(self, event_type: str) -> None:
        """上一事件不是 confirm_request → 新一批确认开始，序号归零。"""
        if event_type != "confirm_request" and self._last_was_confirm:
            self._confirm_seq = 0
        self._last_was_confirm = event_type == "confirm_request"

    def _map_tool_call_start(self, event: AgentEvent) -> dict[str, Any]:
        """规则 4：arguments → argsJson（解析成功附 args；失败省略）+ 簿记。"""
        call = event.call
        if call is None:
            return {"type": "tool_call_start", "call": {"id": "", "name": "", "argsJson": ""}}
        record: dict[str, Any] = {
            "id": call.id,
            "name": call.name,
            "argsJson": call.arguments,
        }
        try:
            parsed = json.loads(call.arguments) if call.arguments else None
            if isinstance(parsed, dict):
                record["args"] = parsed
        except (TypeError, ValueError):
            pass  # 非法 JSON：args 省略，不炸流
        self._call_book[call.id] = {
            "name": call.name,
            "call": record,
            "t0": time.monotonic(),
        }
        return {"type": "tool_call_start", "call": record}

    def _map_tool_result(self, event: AgentEvent) -> dict[str, Any]:
        """规则 5：output → content；name/call/ms 由簿记回填；meta 省略。"""
        result = event.result
        if result is None:
            return {
                "type": "tool_result",
                "call": {"id": "", "name": "", "argsJson": ""},
                "result": {"callId": "", "name": "", "ok": False, "content": ""},
                "ms": 0,
            }
        book = self._call_book.get(result.call_id) or {}
        started = book.get("t0")
        ms = int((time.monotonic() - started) * 1000) if started is not None else 0
        name = str(book.get("name") or "")
        ts_result: dict[str, Any] = {
            "callId": result.call_id,
            "name": name,
            "ok": result.ok,
            "content": result.output,
        }
        if result.error:
            ts_result["error"] = result.error
        call = book.get("call") or {"id": result.call_id, "name": name, "argsJson": ""}
        return {"type": "tool_result", "call": call, "result": ts_result, "ms": ms}

    def _map_budget(self, event: AgentEvent) -> list[dict[str, Any]]:
        """规则 7：used_pct≥1 → alert(1.0)+exhausted；≥0.8 → alert(0.8)。"""
        pct = event.used_pct or 0.0
        level = 1.0 if pct >= 1.0 else 0.8
        events: list[dict[str, Any]] = [
            {
                "type": "budget_alert",
                "level": level,
                "usedTokenPct": min(pct, 1.0),
                "usedCostPct": 0.0,  # A5-3：本版 cost 恒 0
            }
        ]
        if pct >= 1.0:
            events.append({"type": "budget_exhausted", "summary": _BUDGET_EXHAUSTED_TEXT})
        return events
