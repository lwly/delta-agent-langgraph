#!/usr/bin/env python3
"""从 FakeChatModel 实际输出生成/校验三剧本 fixture（T02）。

本模块的「剧本」指的是 FakeChatModel 在两个历史状态下的确定性 chunk 序列，
不是旧版 SSE StreamEvent 剧本（字段口径已按 LangChain AIMessageChunk 调整）。

用法：::

    uv run python scripts/fake-provider-scenes.py --out tests/fixtures/fake-provider-scenes.json
    uv run python scripts/fake-provider-scenes.py --check
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, ToolMessage

from delta_agent_langgraph_core.llm.fake import FAKE_MODES, FINAL_TEXT, LONG_TEXT, FakeChatModel
from delta_agent_langgraph_shared import ProviderError

_FIXTURE = Path(__file__).parents[1] / "tests" / "fixtures" / "fake-provider-scenes.json"


def _history(with_tool_result: bool) -> list[Any]:
    """构造两轮剧本所需的历史消息。"""
    messages: list[Any] = [HumanMessage(content="读取 note.txt 并总结")]
    if with_tool_result:
        messages.append(
            ToolMessage(content="e2e note content", tool_call_id="fake_call_1")
        )
    return messages


async def _scene(mode: str, with_tool_result: bool) -> list[dict[str, Any]]:
    """跑一次剧本并把 chunk 归一为可快照的 JSON 事件。"""
    os.environ.pop("DELTA_FAKE_TOOL", None)
    os.environ.pop("DELTA_FAKE_TOOL_ARGS", None)
    os.environ.pop("DELTA_FAKE_LONG_REPLY", None)
    os.environ["DELTA_FAKE_CHUNK_DELAY_MS"] = "0"
    model = FakeChatModel(mode=mode)  # type: ignore[arg-type]
    chunks: list[Any] = []
    try:
        async for generation in model.astream(_history(with_tool_result)):
            # LangChain 1.9 的 astream 直接产出 AIMessageChunk；兼容旧形态 ChatGenerationChunk。
            chunks.append(getattr(generation, "message", generation))
    except ProviderError as exc:
        return [
            {
                "type": "error",
                "message": exc.message,
                "retriable": getattr(exc, "retriable", False),
            }
        ]

    events: list[dict[str, Any]] = []
    usage: dict[str, int] | None = None
    for chunk in chunks:
        metadata = getattr(chunk, "usage_metadata", None)
        if metadata:
            usage = metadata
        for call_chunk in chunk.tool_call_chunks or []:
            events.append(
                {
                    "type": "tool_call_chunk",
                    "index": call_chunk.get("index"),
                    "id": call_chunk.get("id"),
                    "name": call_chunk.get("name"),
                    "argsChunk": call_chunk.get("args"),
                }
            )
        if isinstance(chunk.content, str) and chunk.content:
            events.append({"type": "text_delta", "text": chunk.content})
    if usage:
        events.append(
            {
                "type": "usage",
                "inputTokens": usage["input_tokens"],
                "outputTokens": usage["output_tokens"],
            }
        )
    return events


async def _export() -> dict[str, Any]:
    """导出完整 fixture（三剧本 × 两轮）。"""
    scripted_first = await _scene("scripted", with_tool_result=False)
    scripted_second = await _scene("scripted", with_tool_result=True)
    error = await _scene("error", with_tool_result=False)
    burn_first = await _scene("burn", with_tool_result=False)
    burn_second = await _scene("burn", with_tool_result=True)
    merged_tool_args = "".join(
        event["argsChunk"] for event in scripted_first if event["type"] == "tool_call_chunk"
    )
    merged_text = "".join(
        event["text"] for event in scripted_second if event["type"] == "text_delta"
    )
    return {
        "format_version": "langgraph-t02-v1",
        "source": "delta_agent_langgraph_core.llm.fake.FakeChatModel",
        "env_var": "DELTA_FAKE_PROVIDER",
        "aux_env": {
            "DELTA_FAKE_CHUNK_DELAY_MS": "0",
            "DELTA_FAKE_LONG_REPLY": "0",
            "DELTA_FAKE_TOOL": "read_file",
            "DELTA_FAKE_TOOL_ARGS": '{"path":"note.txt"}',
        },
        "scenes": {
            "scripted": {
                "description": "无 tool 结果→工具分片；有 tool 结果→终答案分片",
                "turns": [
                    {"when": "no_tool_result_in_history", "events": scripted_first},
                    {"when": "has_tool_result_in_history", "events": scripted_second},
                ],
            },
            "error": {
                "description": "不可重试 ProviderError（零 token）",
                "turns": [{"when": "always", "events": error}],
            },
            "burn": {
                "description": "同构两轮，但每轮 usage 200k/200k",
                "turns": [
                    {"when": "no_tool_result_in_history", "events": burn_first},
                    {"when": "has_tool_result_in_history", "events": burn_second},
                ],
            },
        },
        "assertions": {
            "tool_call_count": sum(
                1 for event in scripted_first if event["type"] == "tool_call_chunk"
            ),
            "merged_tool_args": merged_tool_args,
            "merged_text": merged_text,
            "final_text": FINAL_TEXT,
            "long_reply_text": LONG_TEXT,
            "fake_modes": sorted(FAKE_MODES),
        },
    }


def main() -> int:
    """脚本入口：导出或校验 fixture。"""
    parser = argparse.ArgumentParser(description="FakeChatModel 三剧本 fixture 导出/校验")
    parser.add_argument("--out", type=Path, default=None, help="输出路径")
    parser.add_argument("--check", action="store_true", help="与既有 fixture 比对")
    args = parser.parse_args()

    data = asyncio.run(_export())
    text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    if args.check:
        if not _FIXTURE.exists():
            print(f"fixture 不存在：{_FIXTURE}")
            return 1
        existing = json.loads(_FIXTURE.read_text(encoding="utf-8"))
        if existing != data:
            print("fixture 与 FakeChatModel 实际输出不一致")
            return 1
        print("fixture 校验通过")
        return 0
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
