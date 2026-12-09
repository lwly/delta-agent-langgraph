"""Skills loader / SkillState 单测（M4/T10-2 验收②：frontmatter/双层覆盖/加载状态）。"""

from __future__ import annotations

from pathlib import Path

import pytest

from delta_agent_langgraph_core.skills import (
    SkillState,
    discover_skills,
    parse_skill_md,
)
from delta_agent_langgraph_shared import ConfigDirs


def _write_skill(base: Path, name: str, text: str) -> Path:
    skill_dir = base / name
    skill_dir.mkdir(parents=True)
    path = skill_dir / "SKILL.md"
    path.write_text(text, encoding="utf-8")
    return path


def test_parse_frontmatter_extended_keys(tmp_path: Path) -> None:
    """受限解析：name/description + 扩展 triggers/toolsAllowlist（不引入 YAML）。"""
    text = (
        "---\n"
        "name: deploy\n"
        "description: 部署流程\n"
        "triggers: deploy, 上线\n"
        'toolsAllowlist: ["read_file", "run_command"]\n'
        "---\n"
        "# 正文第一行\n"
        "正文第二行\n"
    )
    path = tmp_path / "SKILL.md"
    path.write_text(text, encoding="utf-8")
    skill = parse_skill_md(text, path, "user")
    assert skill.name == "deploy"
    assert skill.description == "部署流程"
    assert skill.triggers == ["deploy", "上线"]
    assert skill.tools_allowlist == ["read_file", "run_command"]
    assert skill.body == "# 正文第一行\n正文第二行"


def test_parse_frontmatter_missing_keys(tmp_path: Path) -> None:
    """无 frontmatter → name 取目录名、description 空、正文全保留。"""
    path = tmp_path / "SKILL.md"
    path.write_text("只有正文", encoding="utf-8")
    skill = parse_skill_md("只有正文", path, "project")
    assert skill.name == tmp_path.name
    assert skill.description == "" and skill.body == "只有正文"
    assert skill.triggers == [] and skill.tools_allowlist == []


def test_discover_dual_layer_and_corruption(home: Path, tmp_path: Path) -> None:
    """双层发现（~/.delta-lg/skills + <root>/.delta-lg/skills）；损坏目录跳过不中断。"""
    user_base = ConfigDirs.user_file("skills")
    _write_skill(user_base, "user_skill", "---\ndescription: 用户级\n---\nU")
    project_root = tmp_path / "proj"
    project_base = project_root / ".delta-lg" / "skills"
    _write_skill(project_base, "project_skill", "---\ndescription: 项目级\n---\nP")
    # 损坏条目：无 SKILL.md 的目录 + 编码损坏文件
    (project_base / "broken").mkdir()
    (project_base / "badfile").write_text("not-a-dir", encoding="utf-8")
    skills = discover_skills(project_root)
    names = {skill.name: skill.source for skill in skills}
    assert names == {"user_skill": "user", "project_skill": "project"}


def test_layered_project_overrides_user(home: Path, tmp_path: Path) -> None:
    """同名 Skill：项目级覆盖用户级。"""
    _write_skill(
        ConfigDirs.user_file("skills"), "dup", "---\ndescription: 用户版\n---\n用户正文"
    )
    project_root = tmp_path / "proj"
    _write_skill(
        project_root / ".delta-lg" / "skills",
        "dup",
        "---\ndescription: 项目版\n---\n项目正文",
    )
    state = SkillState(project_root)
    assert state.names() == ["dup"]
    assert state.load("dup") == "项目正文"
    assert state.unload("dup") == "项目正文"


def test_listings_load_unload_flow(home: Path) -> None:
    """listings() = `name — description`；load/unload/loaded_texts 两阶段加载。"""
    _write_skill(
        ConfigDirs.user_file("skills"), "alpha", "---\ndescription: Alpha 技能\n---\nALPHA 正文"
    )
    state = SkillState(None)
    assert state.listings() == ["alpha — Alpha 技能"]
    assert state.load("alpha") == "ALPHA 正文"
    assert state.loaded_texts() == ["alpha:\nALPHA 正文"]
    assert state.loaded_names() == ["alpha"]
    assert state.unload("alpha") == "ALPHA 正文"
    assert state.loaded_texts() == []
    with pytest.raises(Exception, match="未知 Skill: ghost"):
        state.load("ghost")
    with pytest.raises(Exception, match="Skill 未加载: alpha"):
        state.unload("alpha")


def test_session_override_layer(home: Path) -> None:
    """会话级覆盖（session_overrides）高于磁盘层。"""
    _write_skill(ConfigDirs.user_file("skills"), "x", "---\ndescription: 磁盘版\n---\n磁盘")
    state = SkillState(None, session_overrides={"x": "会话正文"})
    assert state.load("x") == "会话正文"
