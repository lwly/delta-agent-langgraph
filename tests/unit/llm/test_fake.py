"""T02 验收 ③–⑤：FakeChatModel 三剧本、零网络零密钥、分片累加。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessageChunk, HumanMessage, ToolMessage

from delta_agent_langgraph_core.llm import ChunkReader, FakeChatModel
from delta_agent_langgraph_core.llm.fake import FAKE_MODES, FINAL_TEXT, LONG_TEXT
from delta_agent_langgraph_shared import ProviderError

_FIXTURE = Path(__file__).parents[2] / "fixtures" / "fake-provider-scenes.json"


async def _chunks(model: FakeChatModel, with_tool_result: bool = False) -> list[AIMessageChunk]:
    messages: list[Any] = [HumanMessage(content="读取 note.txt 并总结")]
    if with_tool_result:
        messages.append(ToolMessage(content="e2e note content", tool_call_id="fake_call_1"))
    return [chunk async for chunk in model.astream(messages)]


def _payload(chunks: list[AIMessageChunk]) -> list[AIMessageChunk]:
    """去掉 BaseChatModel.astream 追加的末尾空 usage chunk。"""
    return [chunk for chunk in chunks if chunk.content or chunk.tool_call_chunks]


def _usage(chunks: list[AIMessageChunk]) -> Any:
    """取流中首个非空 usage_metadata。"""
    for chunk in chunks:
        use = ChunkReader.usage(chunk)
        if use is not None:
            return use
    return None


def test_fake_modes_registry() -> None:
    assert FAKE_MODES == frozenset({"scripted", "error", "burn"})


async def test_scripted_first_call_tool_call_chunks_accumulate() -> None:
    model = FakeChatModel(mode="scripted")
    chunks = await _chunks(model)
    payload = _payload(chunks)
    assert len(payload) == 3
    assert [len(chunk.tool_call_chunks or []) for chunk in payload] == [1, 1, 1]
    calls = ChunkReader.tool_calls(payload)
    assert len(calls) == 1
    assert calls[0]["name"] == "read_file"
    assert calls[0]["id"] == "fake_call_1"
    assert calls[0]["args"] == {"path": "note.txt"}
    use = _usage(chunks)
    assert use is not None and (use.input_tokens, use.output_tokens) == (100, 20)


async def test_scripted_second_call_final_text_chunks() -> None:
    model = FakeChatModel(mode="scripted")
    chunks = _payload(await _chunks(model, with_tool_result=True))
    text = "".join(ChunkReader.text_blocks(chunk)[0] for chunk in chunks)
    assert text == FINAL_TEXT
    assert all(len(ChunkReader.text_blocks(chunk)[0]) <= 8 for chunk in chunks)
    use = _usage(chunks)
    assert use is not None and use.input_tokens == 100


async def test_error_mode_raises_non_retriable_provider_error() -> None:
    model = FakeChatModel(mode="error")
    with pytest.raises(ProviderError) as exc_info:
        await _chunks(model)
    assert exc_info.value.code == "provider_error"
    assert getattr(exc_info.value, "retriable", False) is False


async def test_burn_mode_usage_metadata_overshoots_budget() -> None:
    model = FakeChatModel(mode="burn")
    chunks = await _chunks(model)
    use = _usage(chunks)
    assert use is not None and use.input_tokens == 200_000 and use.output_tokens == 200_000


async def test_bind_tools_returns_self_and_agenerate_works() -> None:
    model = FakeChatModel(mode="scripted")
    assert model.bind_tools([]) is model
    result = await model._agenerate([HumanMessage(content="任务")])
    message = result.generations[0].message
    assert message.tool_calls[0]["name"] == "read_file"
    assert message.usage_metadata is not None


async def test_aux_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DELTA_FAKE_TOOL", "mcp__fs__read")
    monkeypatch.setenv("DELTA_FAKE_TOOL_ARGS", '{"file":"a.txt"}')
    monkeypatch.setenv("DELTA_FAKE_LONG_REPLY", "1")
    monkeypatch.setenv("DELTA_FAKE_CHUNK_DELAY_MS", "0")
    model = FakeChatModel(mode="scripted")
    chunks = _payload(await _chunks(model))
    assert ChunkReader.tool_calls(chunks)[0]["name"] == "mcp__fs__read"
    assert ChunkReader.tool_calls(chunks)[0]["args"] == {"file": "a.txt"}
    text_chunks = _payload(await _chunks(model, with_tool_result=True))
    assert "".join(ChunkReader.text_blocks(c)[0] for c in text_chunks) == LONG_TEXT


def test_scenes_fixture_matches_fake_output() -> None:
    data = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    assert data["format_version"] == "langgraph-t02-v1"
    assert set(data["scenes"]) == FAKE_MODES
    scripted = data["scenes"]["scripted"]["turns"]
    assert len(scripted[0]["events"]) == 4  # 3 tool_call_chunk + usage
    assert data["assertions"]["merged_tool_args"] == '{"path":"note.txt"}'
    assert data["assertions"]["merged_text"] == FINAL_TEXT
    error = data["scenes"]["error"]["turns"][0]["events"]
    assert error[0]["type"] == "error" and error[0]["retriable"] is False
    burn = data["scenes"]["burn"]["turns"][0]["events"]
    usage = next(event for event in burn if event["type"] == "usage")
    assert usage["inputTokens"] == usage["outputTokens"] == 200_000
