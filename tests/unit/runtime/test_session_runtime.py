"""SessionRuntime 单测（M4/T10-2：project_id / project_root 缓存预热口径）。"""

from __future__ import annotations

from pathlib import Path

from delta_agent_langgraph_core.runtime.session_runtime import SessionRuntime
from delta_agent_langgraph_core.session.store import SessionStore


async def test_register_session_caches_id_and_root(tmp_path: Path) -> None:
    """register_session 预热 project_id 与 project_root（skill_state 项目级发现依赖）。"""
    store = await SessionStore.create(tmp_path / "agent.db")
    try:
        root = tmp_path / "proj-root"
        root.mkdir()
        project = await store.create_project("demo", str(root))
        session = await store.create_session(project.id)
        runtime = SessionRuntime(store)
        # 预热前：缓存为空
        assert runtime.project_id_for(session.id) == ""
        assert runtime.project_root_for(session.id) == ""
        returned = await runtime.register_session(session.id)
        assert returned == project.id
        assert runtime.project_id_for(session.id) == project.id
        assert runtime.project_root_for(session.id) == str(root)
        # skill_state 缺省回落缓存 root（SkillState 项目级扫描 <root>/.delta-lg/skills）
        state = runtime.skill_state(session.id)
        assert "deploy-skill-probe" not in state.names()  # 无 Skill 时仅验证不炸
        assert runtime.skill_state(session.id) is state  # 会话级单例
        # 未登记会话：回退空串 / None（不炸）
        assert runtime.project_id_for("ghost") == ""
        assert runtime.project_root_for("ghost") == ""
    finally:
        await store.close()


async def test_skill_state_root_fallback_requires_warmup(tmp_path: Path) -> None:
    """root 缓存是项目级 Skill 发现的前提：预热后可见、未登记会话不可见。"""
    store = await SessionStore.create(tmp_path / "agent.db")
    try:
        root = tmp_path / "proj-root"
        skill_dir = root / ".delta-lg" / "skills" / "probe"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\ndescription: probe\n---\n正文", encoding="utf-8"
        )
        project = await store.create_project("demo", str(root))
        session = await store.create_session(project.id)
        runtime = SessionRuntime(store)
        await runtime.register_session(session.id)
        assert runtime.skill_state(session.id).names() == ["probe"]
        # 未登记会话：SkillState(None) 仅用户级 → 项目级 Skill 不可见
        assert runtime.skill_state("other-session").names() == []
    finally:
        await store.close()
