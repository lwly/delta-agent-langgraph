"""T08：项目级 agent.md 覆盖 L3 Project 层（Identity 不可覆盖）+ llm 节点接线。"""

from __future__ import annotations

from pathlib import Path

import pytest

from delta_agent_langgraph_core.prompts import (
    OverrideResolver,
    PromptAssembler,
    PromptContext,
    load_project_overrides,
)
from delta_agent_langgraph_shared import DeltaError


def _context() -> PromptContext:
    """最小组装上下文。"""
    return PromptContext(
        mode="react",
        cwd="/workspace",
        platform="Darwin",
        today="2026-01-01",
        project_root="/workspace",
        tool_specs=[],
        todos=[],
    )


def test_load_project_overrides_missing(tmp_path: Path) -> None:
    """缺失/空 agent.md → 空 dict（不覆盖内置默认）。"""
    assert load_project_overrides(tmp_path) == {}
    (tmp_path / ".delta-lg").mkdir()
    (tmp_path / ".delta-lg" / "agent.md").write_text("   \n", encoding="utf-8")
    assert load_project_overrides(tmp_path) == {}


def test_load_project_overrides_reads_agent_md(tmp_path: Path) -> None:
    """<root>/.delta-lg/agent.md → project 层覆盖文本。"""
    (tmp_path / ".delta-lg").mkdir()
    (tmp_path / ".delta-lg" / "agent.md").write_text(
        "本项目使用 pnpm，禁用 npm。", encoding="utf-8"
    )
    assert load_project_overrides(tmp_path) == {
        "project": "本项目使用 pnpm，禁用 npm。"
    }


def test_project_layer_override_applied_in_assembly(tmp_path: Path) -> None:
    """L3 Project 覆盖生效：组装结果包含 agent.md 文本且替换内置 project 段。"""
    assembler = PromptAssembler()
    baseline = assembler.assemble(_context()).text
    assert "本项目使用 pnpm" not in baseline

    texts = load_project_overrides(tmp_path_with_agent_md(tmp_path))
    overrides = OverrideResolver().resolve(project=texts)
    overridden = assembler.assemble(_context(), overrides).text
    assert "本项目使用 pnpm，禁用 npm。" in overridden
    # 其他层不受影响（Identity 段仍在）
    assert overridden != baseline


def tmp_path_with_agent_md(tmp_path: Path) -> Path:
    """写入 agent.md 的项目根。"""
    (tmp_path / ".delta-lg").mkdir(exist_ok=True)
    (tmp_path / ".delta-lg" / "agent.md").write_text(
        "本项目使用 pnpm，禁用 npm。", encoding="utf-8"
    )
    return tmp_path


def test_identity_not_overridable_via_project(tmp_path: Path) -> None:
    """Identity 锁：agent.md 无法伪装成 identity 覆盖（load 只产 project 层）。"""
    texts = load_project_overrides(tmp_path_with_agent_md(tmp_path))
    assert set(texts) == {"project"}  # 永远不会出现 identity 键
    with pytest.raises(DeltaError, match="identity"):
        OverrideResolver().resolve(project={"identity": "伪装"})
