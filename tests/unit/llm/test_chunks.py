"""T02 验收 chunk 归一：文本/reasoning/usage/tool_call_chunks。"""

from __future__ import annotations

from langchain_core.messages import AIMessageChunk

from delta_agent_langgraph_core.llm import ChunkReader


def test_text_and_reasoning_blocks() -> None:
    plain = AIMessageChunk(content="你好")
    assert ChunkReader.text_blocks(plain) == ["你好"]
    assert ChunkReader.reasoning_blocks(plain) == []

    thinking = AIMessageChunk(
        content=[
            {"type": "thinking", "thinking": "先解析参数", "signature": "sig"},
            {"type": "text", "text": "开始"},
        ]
    )
    assert "先解析参数" in ChunkReader.reasoning_blocks(thinking)
    assert "开始" in ChunkReader.text_blocks(thinking)


def test_usage_from_metadata() -> None:
    chunk = AIMessageChunk(
        content="", usage_metadata={"input_tokens": 11, "output_tokens": 4, "total_tokens": 15}
    )
    use = ChunkReader.usage(chunk)
    assert use is not None
    assert use.model_dump(by_alias=True) == {
        "inputTokens": 11,
        "outputTokens": 4,
        "costUsd": None,
    }
    assert ChunkReader.usage(AIMessageChunk(content="x")) is None


def test_accumulate_tool_call_chunks() -> None:
    first = AIMessageChunk(
        content="", tool_call_chunks=[{"name": "read_file", "args": '{"pa', "id": "c1", "index": 0}]
    )
    second = AIMessageChunk(content="", tool_call_chunks=[{"args": 'th":"a.txt"}', "index": 0}])
    assert len(ChunkReader.tool_call_chunks(first)) == 1
    calls = ChunkReader.tool_calls([first, second])
    assert calls[0]["name"] == "read_file"
    assert calls[0]["id"] == "c1"
    assert calls[0]["args"] == {"path": "a.txt"}
    assert ChunkReader.accumulate([]).content == ""
