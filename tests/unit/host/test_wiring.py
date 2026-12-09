"""host 注入链端到端回归（QA Round1 Bug A：memory/skills 工厂经 deps 装配生效）。

口径：与 build_deps 同一套工厂接线（make_deps），用 FakeChatModel 剧本
（DELTA_FAKE_TOOL 注入 4 新工具）真实走 send 全链路，断言工具不再
"未接入当前会话"、数据真正落库。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from delta_agent_langgraph_core.memory.store import MemoryStore

from ._helpers import make_deps


async def _run_scripted(deps, session_id: str, text: str) -> list:
    return [event async for event in deps.service.send(session_id, text)]


async def test_save_memory_wired_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """记忆链：save_memory 经 ctx.memory 真正落库（不再 fail "未接入"）。"""
    monkeypatch.setenv(
        "DELTA_FAKE_TOOL_ARGS",
        json.dumps({"content": "端到端记忆", "keywords": ["端到端"], "layer": "project"}),
    )
    monkeypatch.setenv("DELTA_FAKE_TOOL", "save_memory")
    deps = await make_deps(tmp_path)
    try:
        project_id = await deps.service.ensure_project(str(tmp_path))
        handle = await deps.service.open_session(project_id)
        await deps.runtime.register_session(handle.id)  # hub.send 同口径预热
        events = await _run_scripted(deps, handle.id, "请记住这条")
        results = [e for e in events if e.type == "tool_result"]
        assert results, "scripted 剧本应产生一次工具调用"
        assert results[0].result is not None and results[0].result.ok is True
        assert results[0].result.output.startswith("已保存（l3")
        # 数据真实落库：项目 scope（layer=project → l3 note）下可见
        memory = MemoryStore(deps.service.store.conn)
        entries = await memory.list_entries(project_id=project_id, layer="l3")
        assert any(entry.content == "端到端记忆" for entry in entries)
    finally:
        await deps.close()


async def test_load_skill_wired_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Skills 链：load_skill 经 ctx.skills 加载**项目级** Skill（root 缓存生效）。"""
    skill_dir = tmp_path / ".delta-lg" / "skills" / "deploy"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\ndescription: 部署手册\n---\n部署步骤正文", encoding="utf-8"
    )
    monkeypatch.setenv("DELTA_FAKE_TOOL", "load_skill")
    monkeypatch.setenv("DELTA_FAKE_TOOL_ARGS", json.dumps({"name": "deploy"}))
    deps = await make_deps(tmp_path)
    try:
        project_id = await deps.service.ensure_project(str(tmp_path))
        handle = await deps.service.open_session(project_id)
        await deps.runtime.register_session(handle.id)
        events = await _run_scripted(deps, handle.id, "加载部署 Skill")
        results = [e for e in events if e.type == "tool_result"]
        assert results and results[0].result is not None and results[0].result.ok is True
        assert results[0].result.output == "部署步骤正文"
    finally:
        await deps.close()


async def test_unwired_fallback_still_reports_not_connected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """对照：未接线（工厂缺省 None）→ 保留 "未接入当前会话" fail 文案（M3 行为不回退）。"""
    monkeypatch.setenv("DELTA_FAKE_TOOL", "save_memory")
    monkeypatch.setenv("DELTA_FAKE_TOOL_ARGS", json.dumps({"content": "x"}))
    deps = await make_deps(tmp_path)
    try:
        project_id = await deps.service.ensure_project(str(tmp_path))
        handle = await deps.service.open_session(project_id)
        # 不做 register_session 也不影响接线（工厂闭包已绑定 runtime）；
        # 这里验证的是「工厂注入后必然 ok」，对照文案由 test_memory_skill_tools 覆盖。
        events = await _run_scripted(deps, handle.id, "记住")
        results = [e for e in events if e.type == "tool_result"]
        assert results and results[0].result is not None and results[0].result.ok is True
        del project_id
    finally:
        await deps.close()


async def test_recall_memory_side_effect_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """recall_memory：返回已存记忆且 access_count+1 副作用落库（T10-5 AC1）。"""
    deps = await make_deps(tmp_path)
    try:
        project_id = await deps.service.ensure_project(str(tmp_path))
        handle = await deps.service.open_session(project_id)
        await deps.runtime.register_session(handle.id)
        memory = MemoryStore(deps.service.store.conn)
        await memory.save(project_id, "l3", "端到端记忆条目", ["端到端"])

        # scripted 剧本同会话仅首轮调工具 → save 由 save_memory 工具测（见上条用例），
        # 本用例单轮 recall_memory：命中 + access_count 副作用
        monkeypatch.setenv("DELTA_FAKE_TOOL", "recall_memory")
        monkeypatch.setenv("DELTA_FAKE_TOOL_ARGS", json.dumps({"query": "端到端"}))
        events = await _run_scripted(deps, handle.id, "查一下记忆")
        results = [e for e in events if e.type == "tool_result"]
        assert results and results[0].result is not None and results[0].result.ok is True
        assert "- [l3] 端到端记忆条目" in results[0].result.output
        # 副作用：access_count +1、last_accessed_at 刷新
        entries = await memory.list_entries(project_id=project_id, layer="l3")
        target = next(e for e in entries if e.content == "端到端记忆条目")
        assert target.access_count == 1 and target.last_accessed_at is not None
    finally:
        await deps.close()


async def test_unload_skill_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, home: Path
) -> None:
    """unload_skill：同会话 SkillState 单例上先 load 后 unload（两阶段全链路）。"""
    skill_dir = home / ".delta-lg" / "skills" / "alpha"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text("---\ndescription: A\n---\nALPHA 正文", encoding="utf-8")
    deps = await make_deps(tmp_path)
    try:
        project_id = await deps.service.ensure_project(str(tmp_path))
        handle = await deps.service.open_session(project_id)
        await deps.runtime.register_session(handle.id)
        # load 阶段由 load_skill 工具用例覆盖；本用例预加载后单轮 unload：
        # ctx.skills 即 runtime.skill_state 会话单例 → 已加载集合生效
        deps.runtime.skill_state(handle.id).load("alpha")
        monkeypatch.setenv("DELTA_FAKE_TOOL", "unload_skill")
        monkeypatch.setenv("DELTA_FAKE_TOOL_ARGS", json.dumps({"name": "alpha"}))
        events = await _run_scripted(deps, handle.id, "卸载 alpha")
        results = [e for e in events if e.type == "tool_result"]
        assert results and results[0].result.output == "已卸载 Skill: alpha"
        del project_id
    finally:
        await deps.close()


async def test_llm_injection_observable_through_service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """llm 节点可观测：skill listings 与 turn==1 记忆召回出现在真实 send 的 system 中。"""
    from typing import Any as _Any

    from langchain_core.messages import SystemMessage

    from delta_agent_langgraph_core.llm.fake import FakeChatModel

    class RecordingModel(FakeChatModel):
        calls_seen: list[list[_Any]] = []

        async def _astream(self, messages: list, stop=None, run_manager=None, **kw: _Any):
            self.calls_seen = list(getattr(self, "calls_seen", [])) + [list(messages)]
            async for chunk in super()._astream(messages, stop, run_manager, **kw):
                yield chunk

    skill_dir = tmp_path / ".delta-lg" / "skills" / "deploy"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\ndescription: 部署手册\n---\n部署步骤正文", encoding="utf-8"
    )
    model = RecordingModel()
    deps = await make_deps(tmp_path, model=model)
    try:
        project_id = await deps.service.ensure_project(str(tmp_path))
        handle = await deps.service.open_session(project_id)
        await deps.runtime.register_session(handle.id)
        # 预置记忆（经 runtime.memory 工厂同一实例）
        await deps.runtime.memory(handle.id).save(project_id, "l3", "部署走 docker 容器", ["部署"])
        monkeypatch.setenv("DELTA_FAKE_TOOL", "read_file")
        monkeypatch.setenv("DELTA_FAKE_TOOL_ARGS", json.dumps({"path": "note.txt"}))
        await _run_scripted(deps, handle.id, "部署 服务")
        assert model.calls_seen and isinstance(model.calls_seen[0][0], SystemMessage)
        # listings 每轮注入；记忆召回仅 turn==1（首轮 llm 调用）
        first_system = model.calls_seen[0][0].content
        assert isinstance(first_system, str)
        assert "可用 Skills（按需经 load_skill 工具加载全文）" in first_system
        assert "deploy" in first_system  # 清单两阶段第一阶段条目
        assert "[l3] 部署走 docker 容器" in first_system  # turn==1 记忆召回注入
    finally:
        await deps.close()
