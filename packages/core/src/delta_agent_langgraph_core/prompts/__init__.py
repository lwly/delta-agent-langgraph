"""prompts —— SystemPrompt 七层组装（L1–L7）+ 三级覆盖 + 模式段。

本模块的「提示词」指的是每轮 LLM 调用前组装的 system 文本，
不是用户输入、工具 schema 或工作集消息（后者属 graph/state.py）。
"""

from .assembler import PromptAssembler, SystemPrompt
from .layers import (
    LAYER_HEADERS,
    LAYER_ORDER,
    IdentityLayer,
    PromptContext,
    PromptLayer,
    PromptSection,
    default_layers,
)
from .mode_prompt import MODE_PROMPTS, mode_prompt_segment
from .overrides import OverrideResolver, OverrideSet, load_project_overrides

__all__ = [
    "LAYER_HEADERS",
    "LAYER_ORDER",
    "MODE_PROMPTS",
    "IdentityLayer",
    "OverrideResolver",
    "OverrideSet",
    "PromptAssembler",
    "PromptContext",
    "PromptLayer",
    "PromptSection",
    "SystemPrompt",
    "default_layers",
    "load_project_overrides",
    "mode_prompt_segment",
]
