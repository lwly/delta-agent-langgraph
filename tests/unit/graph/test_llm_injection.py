"""llm 节点 M4 注入单测（T10-2 验收：turn==1 记忆召回 / Skills 双阶段 / M3 零回退）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage

from delta_agent_langgraph_core.context import ContextCompressor
from delta_agent_langgraph_core.graph.nodes.llm import llm_node
from delta_agent_langgraph_core.graph.state import RunLimits
from delta_agent_langgraph_core.llm.fake import FakeChatModel
from delta_agent_langgraph_core.memory import MemoryStore
from delta_agent_langgraph_core.prompts import PromptAssembler
from delta_agent_langgraph_core.session.store import SessionStore
from delta_agent_langgraph_core.skills import SkillState
from delta_agent_langgraph_core.tools.registry import ToolRegistry


class RecordingModel(FakeChatModel):
    """记录 astream 入参（system 组装结果验证口）。"""

    seen: list[Any] = []

    async def _astream(self, messages: list, stop=None, run_manager=None, **kwargs: Any):
        self.seen = list(messages)
        async for chunk in super()._astream(messages, stop, run_manager, **kwargs):
            yield chunk


def _limits(tmp_path: Path) -> RunLimits:
    return RunLimits(
        max_turns=10, token_budget=100_000, project_root=tmp_path,
        session_id="limits-session", project_id="limits-project",
    )


def _state(text: str, turn: int) -> dict[str, Any]:
    return {
        "messages": [HumanMessage(content=text)],
        "turn": turn,
        "budget": {},
        "heals": 0,
        "in_flight": {},
        "todos": [],
    }


def _system_of(model: RecordingModel) -> str:
    assert model.seen and isinstance(model.seen[0].content, str)
    return model.seen[0].content


async def test_memory_recall_injected_on_turn_1(tmp_path: Path) -> None:
    """turn==1：按最新 user 文本召回 → system 注入 ``[l2] 内容`` 行（A5-4）。"""
    store = await SessionStore.create(tmp_path / "agent.db")
    memory = MemoryStore(store.conn)
    await memory.save("proj-1", "l2", "部署走 docker 容器", ["部署"])
    calls: list[str] = []

    def memory_factory(session_id: str) -> MemoryStore:  # 同步工厂（llm_node 闭包注入口径）
        calls.append(session_id)
        return memory

    model = RecordingModel()
    await llm_node(
        _state("部署 docker 服务", 1),
        model=model,
        registry=_registry(),
        limits=_limits(tmp_path),
        assembler=PromptAssembler(),
        compressor=ContextCompressor(window_tokens=10_000_000),
        config={"configurable": {"session_id": "sess-a"}},
        memory_factory=memory_factory,
        project_id_provider=lambda session_id: "proj-1",
    )
    system = _system_of(model)
    assert "[l2] 部署走 docker 容器" in system
    assert calls == ["sess-a"]  # session_id 取自 configurable（M4 注入链）
    await store.close()


async def test_memory_recall_skipped_on_turn_2(tmp_path: Path) -> None:
    """turn>1：不召回（对齐旧版「run 前召回一次」，避免每轮重复注入）。"""
    store = await SessionStore.create(tmp_path / "agent.db")
    memory = MemoryStore(store.conn)
    await memory.save("proj-1", "l2", "部署走 docker 容器", ["部署"])
    calls: list[int] = []

    def memory_factory(session_id: str) -> MemoryStore:
        calls.append(1)
        return memory

    model = RecordingModel()
    await llm_node(
        _state("部署 docker 服务", 2),
        model=model,
        registry=_registry(),
        limits=_limits(tmp_path),
        assembler=PromptAssembler(),
        compressor=ContextCompressor(window_tokens=10_000_000),
        memory_factory=memory_factory,
        project_id_provider=lambda session_id: "proj-1",
    )
    assert calls == []
    system = _system_of(model)
    assert "（无相关长期记忆）" in system  # 占位文案（M3 快照不变）
    assert "相关长期记忆（recall_memory 可检索更多）" not in system  # 无注入正文
    await store.close()


async def test_skill_injection_two_stage(tmp_path: Path, home: Path) -> None:
    """Skills 双阶段：清单（listings）与已加载全文（loaded_texts）都注入 system。"""
    skill_dir = home / ".delta-lg" / "skills" / "deploy"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\ndescription: 部署手册\ntriggers: 部署\n---\n部署步骤全文", encoding="utf-8"
    )
    state = SkillState(None)
    state.load("deploy")
    listings = state.listings()
    assert listings and "deploy" in listings[0]
    model = RecordingModel()
    await llm_node(
        _state("请部署", 1),
        model=model,
        registry=_registry(),
        limits=_limits(tmp_path),
        assembler=PromptAssembler(),
        compressor=ContextCompressor(window_tokens=10_000_000),
        config={"configurable": {"session_id": "sess-b"}},
        skill_factory=lambda session_id: state,
    )
    system = _system_of(model)
    assert "可用 Skills（按需经 load_skill 工具加载全文）" in system
    assert "deploy" in system
    assert "已加载 Skills（经 unload_skill 卸载）" in system
    assert "部署步骤全文" in system


async def test_no_factories_m3_baseline_unchanged(tmp_path: Path) -> None:
    """M3 零回退：不注入工厂 → 占位文案与 M3 快照完全一致。"""
    model = RecordingModel()
    await llm_node(
        _state("普通任务", 1),
        model=model,
        registry=_registry(),
        limits=_limits(tmp_path),
        assembler=PromptAssembler(),
        compressor=ContextCompressor(window_tokens=10_000_000),
    )
    system = _system_of(model)
    assert "（无相关长期记忆）" in system
    assert "（未发现可用 Skills，功能属 T08 批次）" in system


async def test_session_id_falls_back_to_limits(tmp_path: Path) -> None:
    """无 config 注入（CLI 单会话路径）→ session_id 回落 limits.session_id。"""
    store = await SessionStore.create(tmp_path / "agent.db")
    memory = MemoryStore(store.conn)
    seen: list[str] = []

    def memory_factory(session_id: str) -> MemoryStore:
        seen.append(session_id)
        return memory

    model = RecordingModel()
    await llm_node(
        _state("部署服务", 1),
        model=model,
        registry=_registry(),
        limits=_limits(tmp_path),
        assembler=PromptAssembler(),
        compressor=ContextCompressor(window_tokens=10_000_000),
        memory_factory=memory_factory,
        project_id_provider=lambda session_id: None,
    )
    assert seen == ["limits-session"]
    await store.close()


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_builtins()
    return registry
