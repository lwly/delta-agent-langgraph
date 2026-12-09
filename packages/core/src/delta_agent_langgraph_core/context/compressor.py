"""ContextCompressor：自研确定性上下文压缩（T12，Q5 回退后落地）。

本模块的「压缩」指的是引擎**工作集**（即将发给 LLM 的消息列表）的滚动摘要化，
不是会话存储的删除——原始消息由会话库持久化且永不删除。触发：tokens ≥ 80%
窗口；目标：压到 55% 以下；保留：最近 6 轮原文 + 更早轮次的滚动摘要。

算法逐行平移旧版 ``delta_agent_core/context/compressor.py`` 的
``_split_turns`` / ``_turn_digest`` / ``maybe_compact``（无 LLM 调用），
差异仅为新增 ``summary_upto``：摘要覆盖的 messages 前缀长度，必落轮次边界，
供 llm 节点按 §2.9 投影工作集。
"""

from __future__ import annotations

from dataclasses import dataclass

from delta_agent_langgraph_shared import Message

from .token_est import TokenEstimator

_SUMMARY_PREFIX = "【历史压缩摘要】以下是更早对话轮次的滚动摘要："
_TRUNC_USER = 200
_TRUNC_TOOL = 150


@dataclass
class CompactionRecord:
    """一次压缩的落库记录（供后续 compactions 表追加）。"""

    summary: str
    compacted_turns: int
    before_tokens: int
    after_tokens: int
    summary_upto: int = 0


@dataclass
class CompactResult:
    """maybe_compact 结果；``triggered=False`` 时 ``compacted`` 即原列表。"""

    triggered: bool
    compacted: list[Message]
    summary: str = ""
    before_tokens: int = 0
    after_tokens: int = 0
    summary_upto: int = 0


def _trunc(text: str, limit: int) -> str:
    """截断并加省略号（与旧版同款）。"""
    cleaned = text.strip()
    return cleaned if len(cleaned) <= limit else cleaned[:limit] + "…"


def _split_turns(messages: list[Message]) -> list[list[Message]]:
    """按轮切分：用户消息与发起工具调用的 assistant 消息开启新一轮。

    后者即一次 ReAct 迭代的起点；工具观察随所属迭代归轮。
    """
    turns: list[list[Message]] = []
    for message in messages:
        boundary = (message.role == "user" and message.tool_call_id is None) or (
            message.role == "assistant" and bool(message.tool_calls)
        )
        if boundary or not turns:
            turns.append([message])
        else:
            turns[-1].append(message)
    return turns


def project_working_set(
    messages: list[Message], summary: str, summary_upto: int
) -> list[Message]:
    """按 §2.9 投影 LLM 工作集：摘要 + 未覆盖消息（messages 通道本身不删）。"""
    if not summary or summary_upto <= 0:
        return messages
    return [Message(role="user", content=summary), *messages[summary_upto:]]


class ContextCompressor:
    """80% 触发 / 55% 目标 / 最近 6 轮保留（阈值均可配，无 LLM 调用）。"""

    def __init__(
        self,
        window_tokens: int = 128_000,
        trigger_pct: float = 0.80,
        target_pct: float = 0.55,
        keep_recent_turns: int = 6,
        estimator: TokenEstimator | None = None,
    ) -> None:
        self.window_tokens = window_tokens
        self.trigger_pct = trigger_pct
        self.target_pct = target_pct
        self.keep_recent_turns = keep_recent_turns
        self.estimator = estimator or TokenEstimator()
        #: 原始消息永不删除：压缩历史以记录形式追加留存。
        self.compactions: list[CompactionRecord] = []

    def tokens_of(self, messages: list[Message]) -> int:
        """按统一口径估算消息列表 token。"""
        return self.estimator.estimate_messages(messages)

    async def maybe_compact(
        self, messages: list[Message], turn: int = 0
    ) -> CompactResult:
        """按需压缩；不触发时原样返回（输入列表不被修改）。

        Args:
            messages: 当前工作集（shared.Message 列表）。
            turn: 当前轮次，仅保留在方法签名供调用方记录事件，算法本身不依赖。
        """
        del turn  # 确定性摘要与轮次无关，参数仅为节点调用契约统一。
        before = self.tokens_of(messages)
        if before < self.trigger_pct * self.window_tokens:
            return CompactResult(triggered=False, compacted=messages, before_tokens=before)

        turns = _split_turns(messages)
        keep = turns[-self.keep_recent_turns :]
        older = turns[: -self.keep_recent_turns]
        prev_summary = ""
        if older and older[0] and older[0][0].content.startswith(_SUMMARY_PREFIX):
            prev_summary = older[0][0].content
            older = older[1:]
        summary = self._build_summary(prev_summary, older)
        kept_flat = [message for turn_messages in keep for message in turn_messages]
        summary_upto = len(messages) - len(kept_flat)
        compacted = [Message(role="user", content=summary), *kept_flat]
        after = self.tokens_of(compacted)

        # 逐轮丢弃最旧的保留轮并折入摘要，直到降到目标线或仅剩 1 轮。
        while after >= self.target_pct * self.window_tokens and len(keep) > 1:
            dropped = keep.pop(0)
            summary += "\n" + self._turn_digest(dropped)
            kept_flat = [message for turn_messages in keep for message in turn_messages]
            summary_upto = len(messages) - len(kept_flat)
            compacted = [Message(role="user", content=summary), *kept_flat]
            after = self.tokens_of(compacted)

        if after >= before:
            # 全部轮次都在保留窗口内（或摘要反增）：压缩无收益，不触发。
            return CompactResult(triggered=False, compacted=messages, before_tokens=before)

        self.compactions.append(
            CompactionRecord(
                summary=summary,
                compacted_turns=len(older),
                before_tokens=before,
                after_tokens=after,
                summary_upto=summary_upto,
            )
        )
        return CompactResult(
            triggered=True,
            compacted=compacted,
            summary=summary,
            before_tokens=before,
            after_tokens=after,
            summary_upto=summary_upto,
        )

    def _build_summary(self, prev_summary: str, turns: list[list[Message]]) -> str:
        """滚动摘要：前缀 + 既有摘要 + 各轮确定性转述。"""
        lines: list[str] = []
        if prev_summary:
            lines.append(prev_summary)
        for turn_messages in turns:
            lines.append(self._turn_digest(turn_messages))
        return _SUMMARY_PREFIX + ("\n" + "\n".join(lines) if lines else "\n（无更早轮次）")

    def _turn_digest(self, turn: list[Message]) -> str:
        """单轮确定性转述：用户/助手/工具各按旧版截断规则摘录。"""
        parts: list[str] = []
        for message in turn:
            if message.role == "user":
                parts.append(f"用户: {_trunc(message.content, _TRUNC_USER)}")
            elif message.role == "assistant":
                if message.content.strip():
                    parts.append(f"助手: {_trunc(message.content, _TRUNC_USER)}")
                for call in message.tool_calls or []:
                    parts.append(f"调用工具 {call.name}")
            elif message.role == "tool":
                parts.append(f"工具结果: {_trunc(message.content, _TRUNC_TOOL)}")
        return "- " + "；".join(parts)
