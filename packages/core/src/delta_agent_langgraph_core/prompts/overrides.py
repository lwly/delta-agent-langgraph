"""三级覆盖解析：内置 < 项目级 < 会话级；Identity 层 locked。

本模块的「覆盖」指的是提示词段文本的三级替换（项目级读 <root>/.delta-lg/agent.md），
不是配置文件覆盖或模型参数覆盖。禁止触碰 .delta / .delta-py（§8 红线 5）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from delta_agent_langgraph_shared import ConfigDirs, DeltaError

from .layers import LAYER_ORDER

__all__ = ["OverrideResolver", "OverrideSet", "load_project_overrides"]


@dataclass
class OverrideSet:
    """合并后的覆盖集：layer_id → 覆盖文本；空 dict 表示全部用内置默认。"""

    texts: dict[str, str] = field(default_factory=dict)


class OverrideResolver:
    """三级覆盖合并器（Identity locked）。"""

    def resolve(
        self,
        builtin: dict[str, str] | None = None,
        project: dict[str, str] | None = None,
        session: dict[str, str] | None = None,
    ) -> OverrideSet:
        """按 内置 < 项目 < 会话 合并；项目/会话覆盖 identity 直接抛错。"""
        for src, level in ((project, "项目级"), (session, "会话级")):
            if src and "identity" in src:
                raise DeltaError(
                    f"identity 层为 locked，拒绝{level}覆盖尝试", code="identity_locked"
                )
        merged: dict[str, str] = {}
        for src in (builtin, project, session):
            if src:
                for key, value in src.items():
                    if key not in LAYER_ORDER:
                        raise DeltaError(
                            f"未知提示词层: {key}（合法层: {', '.join(LAYER_ORDER)}）",
                            code="unknown_layer",
                        )
                    merged[key] = value
        return OverrideSet(texts=merged)


def load_project_overrides(project_root: str | Path) -> dict[str, str]:
    """读取项目级覆盖：<root>/.delta-lg/agent.md → project 层文本。

    文件缺失或为空时返回空 dict（不覆盖内置默认）；路径经 ConfigDirs 单一来源。
    """
    path = ConfigDirs.project_dir(Path(project_root)) / "agent.md"
    if not path.is_file():
        return {}
    content = path.read_text("utf-8").strip()
    return {"project": content} if content else {}
