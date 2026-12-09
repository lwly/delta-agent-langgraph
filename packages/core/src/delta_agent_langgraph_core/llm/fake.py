"""零网络零密钥假模型（DELTA_FAKE_PROVIDER 注入，T02）。

本模块的「假模型」指的是 E2E / 单测专用的确定性 ``FakeChatModel(BaseChatModel)``，
不是单测层 MockProvider（进程内桩）。三剧本语义与旧版 ``llm/fake.py`` 逐项对齐：
scripted 两轮「工具调用 → 终答案」、error 不可重试错误、burn 200k/200k 用量。

辅助环境变量沿用旧版：``DELTA_FAKE_TOOL`` / ``DELTA_FAKE_TOOL_ARGS`` /
``DELTA_FAKE_LONG_REPLY`` / ``DELTA_FAKE_CHUNK_DELAY_MS``。

M3（T09）模式图剧本扩展：按最后一条 Human 消息的指令标记识别规划/检查场景——
- 含 ``PLANNER_INSTRUCTION`` 标记（规划阶段）→ 输出计划 JSON（默认两节点依赖链；
  ``DELTA_FAKE_PLAN`` 可整体覆盖；``DELTA_FAKE_PLAN_CYCLE=1`` 输出成环计划）；
- 含 ``CHECKER_INSTRUCTION`` 标记（检查阶段）→ 输出 verdict JSON
  （``DELTA_FAKE_VERDICT=pass|fail``，fail 附 ``DELTA_FAKE_REWORK_PLAN`` 返工计划）。
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator, Iterator
from typing import Any, Literal

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from delta_agent_langgraph_shared import ProviderError

FakeMode = Literal["scripted", "error", "burn"]
FAKE_MODES: frozenset[str] = frozenset({"scripted", "error", "burn"})
FINAL_TEXT = "E2E_FAKE_DONE：任务已完成。"
LONG_TEXT = "\n".join(
    f"E2E_FAKE_LINE_{i}：流式分片用于 SIGINT 竞态窗口。" for i in range(40)
)
_TOOL_ARGS = '{"path":"note.txt"}'
_ERROR_MESSAGE = "e2e fake: fatal provider error"
_USAGE = {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}
_BURN_USAGE = {"input_tokens": 200_000, "output_tokens": 200_000, "total_tokens": 400_000}

# ── M3 模式图场景标记（与 planning.py 指令文案稳定契约对齐）─────────────────
_PLANNER_MARKER = "只输出一个 JSON 数组"
_CHECKER_MARKER = "当前为检查阶段"

#: 默认计划 JSON：两节点依赖链（覆盖拓扑分层：层 1 节点一 → 层 2 节点二）。
DEFAULT_PLAN_JSON = json.dumps(
    [
        {"title": "读取笔记", "detail": "读取 note.txt 并总结要点", "depends_on": []},
        {"title": "汇总结论", "detail": "基于前序结果给出最终结论", "depends_on": [0]},
    ],
    ensure_ascii=False,
)
#: 成环计划（退出码 2 环检测路径：0→1→0）。
CYCLE_PLAN_JSON = json.dumps(
    [
        {"title": "节点甲", "detail": "依赖节点乙", "depends_on": [1]},
        {"title": "节点乙", "detail": "依赖节点甲", "depends_on": [0]},
    ],
    ensure_ascii=False,
)
DEFAULT_VERDICT_JSON = '{"verdict": "pass"}'
DEFAULT_REWORK_PLAN_JSON = json.dumps(
    [{"title": "补充执行", "detail": "补充完成未达成部分", "depends_on": []}],
    ensure_ascii=False,
)


def _last_human_text(messages: list[BaseMessage]) -> str:
    """取最后一条 Human 消息文本（场景标记识别）。"""
    for message in reversed(messages):
        if getattr(message, "type", None) == "human":
            content = message.content
            return content if isinstance(content, str) else str(content)
    return ""


class FakeChatModel(BaseChatModel):
    """按剧本确定性产出 AIMessageChunk 的 ChatModel；不发起任何网络调用。"""

    mode: FakeMode = "scripted"
    calls: int = 0
    chunk_delay_ms: int = 0
    long_reply: bool = False
    tool_name: str = "read_file"
    tool_args: str = _TOOL_ARGS

    @property
    def _llm_type(self) -> str:
        """LangChain 模型类型标识。"""
        return "delta-lg-fake"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        """Fake 无需工具 schema 转换：覆写为返回自身（R9 门禁）。"""
        del tools, kwargs
        return self

    @staticmethod
    def _has_tool_result(messages: list[BaseMessage]) -> bool:
        """历史中是否已有工具结果（决定剧本进入第二轮）。"""
        return any(isinstance(m, ToolMessage) or m.type == "tool" for m in messages)

    def _call_id(self) -> str:
        """当前调用的工具调用 id（首轮为 fake_call_1）。"""
        return f"fake_call_{self.calls}"

    def _usage(self) -> dict[str, int]:
        """当前剧本的 usage_metadata。"""
        return dict(_BURN_USAGE if self.mode == "burn" else _USAGE)

    def _text(self) -> str:
        """终答案文本（支持长回复竞态窗口剧本）。"""
        override = os.environ.get("DELTA_FAKE_LONG_REPLY")
        if override == "1" or (override is None and self.long_reply):
            return LONG_TEXT
        return FINAL_TEXT

    def _tool_call(self) -> tuple[str, str]:
        """工具名与参数（支持环境变量覆盖）。"""
        name = os.environ.get("DELTA_FAKE_TOOL") or self.tool_name
        args = os.environ.get("DELTA_FAKE_TOOL_ARGS") or self.tool_args
        return name, args

    def _check_error(self) -> None:
        """error 剧本抛不可重试 ProviderError。"""
        if self.mode == "error":
            error = ProviderError(_ERROR_MESSAGE)
            error.retriable = False  # type: ignore[attr-defined]
            raise error

    def _scene_text(self, messages: list[BaseMessage]) -> str | None:
        """M3 模式图场景：规划/检查指令标记 → 对应 JSON 文本；否则 None。"""
        last = _last_human_text(messages)
        if _PLANNER_MARKER in last:
            if os.environ.get("DELTA_FAKE_PLAN_CYCLE") == "1":
                return CYCLE_PLAN_JSON
            return os.environ.get("DELTA_FAKE_PLAN") or DEFAULT_PLAN_JSON
        if _CHECKER_MARKER in last:
            verdict = os.environ.get("DELTA_FAKE_VERDICT") or "pass"
            if verdict == "fail":
                rework = os.environ.get("DELTA_FAKE_REWORK_PLAN") or DEFAULT_REWORK_PLAN_JSON
                try:
                    plan = json.loads(rework)
                except (TypeError, ValueError):
                    plan = [{"title": "补充执行", "detail": "", "depends_on": []}]
                return json.dumps({"verdict": "fail", "plan": plan}, ensure_ascii=False)
            return DEFAULT_VERDICT_JSON
        return None

    def _message(self, messages: list[BaseMessage]) -> AIMessage:
        """非流式路径：一次性构造完整 AIMessage。"""
        self._check_error()
        self.calls += 1
        usage = self._usage()
        scene = self._scene_text(messages)
        if scene is not None:
            return AIMessage(content=scene, usage_metadata=usage)
        if not self._has_tool_result(messages):
            name, args = self._tool_call()
            try:
                parsed: Any = json.loads(args)
            except (TypeError, ValueError):
                parsed = {}
            return AIMessage(
                content="",
                tool_calls=[{"name": name, "args": parsed, "id": self._call_id()}],
                usage_metadata=usage,
            )
        return AIMessage(content=self._text(), usage_metadata=usage)

    def _chunks(self, messages: list[BaseMessage]) -> list[AIMessageChunk]:
        """流式路径：构造分片列表（工具参数分两半，文本每 8 字符一片）。"""
        self._check_error()
        self.calls += 1
        usage = self._usage()
        chunks: list[AIMessageChunk] = []
        scene = self._scene_text(messages)
        if scene is not None:
            pieces = [scene[i : i + 8] for i in range(0, len(scene), 8)]
            for index, piece in enumerate(pieces):
                last = index == len(pieces) - 1
                chunks.append(
                    AIMessageChunk(
                        content=piece,
                        usage_metadata=usage if last else None,
                    )
                )
            return chunks
        if not self._has_tool_result(messages):
            name, args = self._tool_call()
            half = len(args) // 2
            tool_call_chunks = [
                {"name": name, "args": "", "id": self._call_id(), "index": 0},
                {"args": args[:half], "index": 0},
                {"args": args[half:], "index": 0},
            ]
            for index, call_chunk in enumerate(tool_call_chunks):
                last = index == len(tool_call_chunks) - 1
                chunks.append(
                    AIMessageChunk(
                        content="",
                        tool_call_chunks=[call_chunk],
                        usage_metadata=usage if last else None,
                    )
                )
            return chunks

        text = self._text()
        pieces = [text[i : i + 8] for i in range(0, len(text), 8)]
        for index, piece in enumerate(pieces):
            last = index == len(pieces) - 1
            chunks.append(
                AIMessageChunk(
                    content=piece,
                    usage_metadata=usage if last else None,
                )
            )
        return chunks

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """同步生成（不延迟、不网络）。"""
        del stop, run_manager, kwargs
        return ChatResult(generations=[ChatGeneration(message=self._message(messages))])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """异步生成（不延迟、不网络）。"""
        del stop, run_manager, kwargs
        return ChatResult(generations=[ChatGeneration(message=self._message(messages))])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        """同步流式生成。"""
        del stop, run_manager, kwargs
        for chunk in self._chunks(messages):
            yield ChatGenerationChunk(message=chunk)

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        """异步流式生成（分片间可读 DELTA_FAKE_CHUNK_DELAY_MS）。"""
        del stop, run_manager, kwargs
        delay = int(os.environ.get("DELTA_FAKE_CHUNK_DELAY_MS") or self.chunk_delay_ms or 0)
        for chunk in self._chunks(messages):
            if delay > 0:
                await asyncio.sleep(delay / 1000)
            yield ChatGenerationChunk(message=chunk)
