"""流式 chunk 归一（T02，替代旧版 sse.py + toolcall_accum.py）。

本模块的「chunk」指的是 LangChain ``AIMessageChunk`` 的文本/reasoning/usage/
tool_call_chunks 载荷，不是网络层 SSE 事件。旧版 163 行自研分片累加代码不再移植；
本模块只做薄读取与按 index 累加的静态助手。
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessageChunk

from delta_agent_langgraph_shared import Usage


class ChunkReader:
    """AIMessageChunk 的静态读取助手（无状态）。"""

    @staticmethod
    def text_blocks(chunk: Any) -> list[str]:
        """取文本块（content 为 str 时直接返回该字符串）。"""
        if isinstance(getattr(chunk, "content", None), str) and chunk.content:
            return [chunk.content]
        blocks = getattr(chunk, "content_blocks", None) or []
        texts: list[str] = []
        for block in blocks:
            if not isinstance(block, dict):
                continue
            if block.get("type") in ("text", "reasoning"):
                value = block.get("text") or block.get("reasoning")
                if isinstance(value, str) and value:
                    texts.append(value)
        return texts

    @staticmethod
    def reasoning_blocks(chunk: Any) -> list[str]:
        """取 reasoning（thinking）块文本。"""
        blocks = getattr(chunk, "content_blocks", None) or []
        reasons: list[str] = []
        for block in blocks:
            if not isinstance(block, dict) or block.get("type") != "reasoning":
                continue
            value = block.get("reasoning") or block.get("thinking")
            if isinstance(value, str) and value:
                reasons.append(value)
        return reasons

    @staticmethod
    def usage(chunk: Any) -> Usage | None:
        """从 usage_metadata 构造 shared.Usage；无用量时返回 None。"""
        metadata = getattr(chunk, "usage_metadata", None)
        if not metadata:
            return None
        input_tokens = metadata.get("input_tokens")
        output_tokens = metadata.get("output_tokens")
        if input_tokens is None or output_tokens is None:
            return None
        return Usage(input_tokens=int(input_tokens), output_tokens=int(output_tokens))

    @staticmethod
    def tool_call_chunks(chunk: Any) -> list[dict[str, Any]]:
        """取尚未累加的 tool_call_chunks 原始分片。"""
        return list(getattr(chunk, "tool_call_chunks", None) or [])

    @staticmethod
    def accumulate(chunks: list[AIMessageChunk]) -> AIMessageChunk:
        """按 index 累加工具调用分片（LangChain 原生 ``__add__``）。"""
        if not chunks:
            return AIMessageChunk(content="")
        merged = chunks[0]
        for chunk in chunks[1:]:
            merged = merged + chunk
        return merged

    @staticmethod
    def tool_calls(chunks: list[AIMessageChunk]) -> list[dict[str, Any]]:
        """累加后取完整 tool_calls（args 为已解析 dict）。"""
        return list(ChunkReader.accumulate(chunks).tool_calls)
