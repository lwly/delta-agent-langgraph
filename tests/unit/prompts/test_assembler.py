"""T04 验收⑤：L1–L7 快照与 Identity 锁。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from delta_agent_langgraph_core.prompts import (
    LAYER_ORDER,
    OverrideResolver,
    PromptAssembler,
    PromptContext,
)
from delta_agent_langgraph_shared import DeltaError, ToolSpec


def _context() -> PromptContext:
    """固定上下文（快照可复现）。"""
    return PromptContext(
        mode="react",
        cwd="/workspace",
        platform="Darwin",
        today="2026-12-08",
        project_root="/workspace",
        tool_specs=[
            ToolSpec(name="read_file", description="读取文件", parameters={"type": "object"})
        ],
        todos=[{"content": "完成 T04", "status": "in_progress"}],
    )


def test_layer_order_is_l1_to_l7() -> None:
    """七层固定顺序：identity → ... → session。"""
    assert LAYER_ORDER == (
        "identity", "environment", "project", "tools", "skills", "memory", "session"
    )


def test_assembled_prompt_snapshot() -> None:
    """完整 system prompt 与 fixture 逐字一致。"""
    fixture = Path(__file__).parents[2] / "fixtures" / "snapshots" / "prompts.json"
    if not fixture.exists():
        pytest.skip("prompts.json 快照尚未生成（运行 scripts/export_prompt_snapshot.py）")
    expected = json.loads(fixture.read_text(encoding="utf-8"))
    result = PromptAssembler().assemble(_context())
    assert result.text == expected["react_system_prompt"]
    assert [section.layer for section in result.sections] == list(LAYER_ORDER)
    assert "## Execution Mode\n当前执行模式：ReAct。" in result.text


def test_identity_lock_in_resolver() -> None:
    """项目级/会话级覆盖 identity → identity_locked。"""
    resolver = OverrideResolver()
    with pytest.raises(DeltaError, match="identity"):
        resolver.resolve(project={"identity": "覆盖身份"})
    with pytest.raises(DeltaError, match="identity"):
        resolver.resolve(session={"identity": "覆盖身份"})


def test_identity_lock_in_assembler() -> None:
    """手构 OverrideSet 绕过 Resolver 时，组装侧二次防御。"""
    from delta_agent_langgraph_core.prompts import OverrideSet

    with pytest.raises(DeltaError, match="identity"):
        PromptAssembler().assemble(
            _context(), OverrideSet(texts={"identity": "覆盖身份"})
        )


def test_static_cache_hits() -> None:
    """第二次 assemble 命中静态段缓存（cache_hits > 0）。"""
    assembler = PromptAssembler()
    assembler.assemble(_context())
    second = assembler.assemble(_context())
    assert second.cache_hits > 0
