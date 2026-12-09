"""llm —— LangChain ChatModel 接入与流式归一化。

本模块的「模型接入」指的是把厂商 ChatModel / FakeChatModel 统一为 LangChain
``BaseChatModel``，不是旧版自研 SSE Provider（SSE 解析与 ToolCall 分片已由框架承担）。
"""

from .chunks import ChunkReader
from .factory import ChatModelFactory, ModelConfig
from .fake import FAKE_MODES, FINAL_TEXT, FakeChatModel, FakeMode

__all__ = [
    "FAKE_MODES",
    "FINAL_TEXT",
    "ChatModelFactory",
    "ChunkReader",
    "FakeChatModel",
    "FakeMode",
    "ModelConfig",
]
