"""PromptAssembler：L1–L7 有序组装 + 静态段 hash 缓存（逐字对齐旧版）。

本模块的「缓存」指的是静态层（static=True）产物的 sha256 键缓存。M1 静态层
build 廉价，命中时无实质收益；cache_hits 自始可用作验证依据。模式段不属七层，
追加在七层之后。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from delta_agent_langgraph_shared import DeltaError

from .layers import LAYER_HEADERS, PromptContext, PromptLayer, PromptSection, default_layers
from .mode_prompt import mode_prompt_segment
from .overrides import OverrideSet

__all__ = ["PromptAssembler", "SystemPrompt"]


@dataclass
class SystemPrompt:
    """组装产物：完整文本 + 各层分段 + 本次缓存命中数（测试/观测用）。"""

    text: str
    sections: list[PromptSection] = field(default_factory=list)
    cache_hits: int = 0


class PromptAssembler:
    """按层顺序组装 SystemPrompt（Identity locked 在组装侧二次防御）。"""

    def __init__(self, layers: list[PromptLayer] | None = None) -> None:
        self._layers = layers if layers is not None else default_layers()
        self._static_cache: dict[str, str] = {}
        self.cache_hits = 0

    def assemble(
        self, ctx: PromptContext, overrides: OverrideSet | None = None
    ) -> SystemPrompt:
        """按 L1–L7 顺序组装；覆盖文本替换层默认；末尾追加模式段。"""
        parts: list[str] = []
        sections: list[PromptSection] = []
        hits = 0
        for layer in self._layers:
            section = layer.build(ctx)
            text = section.text
            if overrides is not None and section.layer in overrides.texts:
                if section.layer == "identity":
                    raise DeltaError(
                        "identity 层为 locked，拒绝提示词覆盖", code="identity_locked"
                    )
                text = overrides.texts[section.layer]
            if section.static:
                key = hashlib.sha256(f"{section.layer}:{text}".encode()).hexdigest()
                cached = self._static_cache.get(key)
                if cached is not None:
                    hits += 1
                    text = cached
                else:
                    self._static_cache[key] = text
            sections.append(
                PromptSection(layer=section.layer, text=text, static=section.static)
            )
            if text.strip():
                parts.append(f"## {LAYER_HEADERS[section.layer]}\n{text}")
        parts.append(f"## Execution Mode\n{mode_prompt_segment(ctx.mode)}")
        self.cache_hits += hits
        return SystemPrompt(text="\n\n".join(parts), sections=sections, cache_hits=hits)
