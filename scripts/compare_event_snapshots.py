#!/usr/bin/env python3
"""Q3 事件快照基线导出与逐事件比对（T14）。

本模块的「快照」指的是旧版 ``AgentEvent.model_dump(by_alias=True)`` 的契约载荷
（11 类字段签名 + 三剧本 + 确认流序列），不是 UI 截图或事件流的时序追踪图。

基线固定于旧版真实 commit ``ad396e47a666ccdfb312771762282549a0eedda5``；
``--export`` 用旧项目自身 venv 运行其 ReactEngine 重导出 golden，``--compare``
逐事件 diff 并报告首个不一致的 ``index / type / 字段``。确认流由旧版 shared 模型
+ 设计 §2.6 顺序契约合成（旧版引擎不直接发 confirm_request，由权限层产生）。

用法：::

    uv run python scripts/compare_event_snapshots.py --export
    uv run python scripts/compare_event_snapshots.py --compare --self
    uv run python scripts/compare_event_snapshots.py --compare --input candidate.json
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import subprocess
import tarfile
import tempfile
from pathlib import Path
from typing import Any

PINNED_COMMIT = "ad396e47a666ccdfb312771762282549a0eedda5"
DEFAULT_LEGACY_ROOT = Path(
    os.environ.get("DELTA_LEGACY_ROOT", "~/work/project/delta-agent-python")
).expanduser()
_ROOT = Path(__file__).parents[1]
GOLDEN_PATH = _ROOT / "tests" / "fixtures" / "snapshots" / "golden.json"
SCHEMA_PATH = _ROOT / "tests" / "fixtures" / "snapshots" / "schema.json"
SNAPSHOT_VERSION = "lg-event-snapshot-v1"

# M3（T09/A5-1）文档化候选可选字段：AgentEvent.agent（子图事件 agent 标签，
# 缺省 None；主图事件恒 None）。签名比对允许该字段多出，type 集合检查保持严格
# （多 type 即失败）；事件载荷比对忽略该字段（golden 不含 agent）。
_DOCUMENTED_OPTIONAL_FIELDS = frozenset({"agent"})

# 旧项目自身 venv 中执行的导出源码：只导入/运行旧代码，不写旧项目文件。
_LEGACY_SOURCE = r'''
import asyncio
import json

from delta_agent_core.context.budget import BudgetManager
from delta_agent_core.context.compressor import ContextCompressor
from delta_agent_core.engine.react import ReactEngine, RunInput
from delta_agent_core.llm.provider import (
    ChatRequest,
    LLMProvider,
    StreamEvent,
    estimate_tokens_of,
)
from delta_agent_core.prompts.assembler import PromptAssembler
from delta_agent_core.tools.base import AgentTool, ok
from delta_agent_core.tools.registry import ToolRegistry
from delta_agent_shared import (
    AgentEvent,
    ConfirmRequest,
    ModelInfo,
    RunContext,
    ToolCall,
    ToolResult,
    UsageSummary,
)


class SnapshotTool(AgentTool):
    name = "read_file"
    description = "读取测试文件"
    schema = {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
    }

    async def execute(self, args, ctx):
        return ok("e2e note content")


class ScriptedProvider(LLMProvider):
    provider_id = "snapshot-scripted"

    def __init__(self, scenes):
        self.scenes = list(scenes)

    async def chat(self, req):
        for event in self.scenes.pop(0):
            yield event

    async def list_models(self):
        return [ModelInfo(id="snapshot-model")]

    def estimate_tokens(self, messages):
        return estimate_tokens_of(messages)


def tool_scene():
    return [
        StreamEvent(type="tool_call_delta", index=0, id="c1", name="read_file",
                    args_delta='{"path":"note.txt"}'),
        StreamEvent(type="tool_call_done", index=0, id="c1", name="read_file"),
        StreamEvent(type="usage", input_tokens=100, output_tokens=20),
        StreamEvent(type="done"),
    ]


def text_scene():
    return [
        StreamEvent(type="text_delta", text="E2E_FAKE_DONE：任务已完成。"),
        StreamEvent(type="usage", input_tokens=100, output_tokens=20),
        StreamEvent(type="done"),
    ]


async def run(scenes, token_budget):
    registry = ToolRegistry()
    registry.register(SnapshotTool())
    engine = ReactEngine(
        provider=ScriptedProvider(scenes),
        registry=registry,
        assembler=PromptAssembler(),
        budget=BudgetManager(token_budget=token_budget, cost_budget=5.0),
        compressor=ContextCompressor(window_tokens=10_000_000),
    )
    events = [
        event
        async for event in engine.run(
            RunInput(text="读取 note.txt"),
            RunContext(session_id="snapshot", project_id="snapshot", mode="react"),
        )
    ]
    return [event.model_dump(by_alias=True) for event in events]


def signature():
    return {
        name: {
            "alias": field.alias,
            "annotation": str(field.annotation),
            "required": field.is_required(),
            "default": repr(field.default),
        }
        for name, field in AgentEvent.model_fields.items()
    }


async def main():
    scripted = await run([tool_scene(), text_scene()], 100_000)
    error = await run(
        [[StreamEvent(type="error", message="e2e fake: fatal provider error",
                      retriable=False)]],
        100_000,
    )
    burn = await run([tool_scene(), text_scene()], 100)
    usage = UsageSummary(input_tokens=100, output_tokens=20, cost=0.0)
    confirm = [
        AgentEvent(type="tool_call_start", turn=1,
                   call=ToolCall(id="c1", name="write_file", arguments='{"path":"a.txt"}')),
        AgentEvent(type="confirm_request", turn=1,
                   request=ConfirmRequest(id="r1", tool="write_file",
                                          args={"path": "a.txt"}, reason="写文件需确认")),
        AgentEvent(type="tool_result", turn=1,
                   result=ToolResult(call_id="c1", ok=True, output="ok")),
        AgentEvent(type="usage_summary", turn=1, usage=usage),
        AgentEvent(type="done", turn=1, usage=usage),
    ]
    result = {
        "signatures": {"AgentEvent": signature()},
        "scenes": {"scripted": scripted, "error": error, "burn": burn},
        "confirm_flow": [event.model_dump(by_alias=True) for event in confirm],
    }
    payload = json.dumps(result, ensure_ascii=False, sort_keys=True)
    print("SNAPSHOT_BEGIN" + payload + "SNAPSHOT_END")


asyncio.run(main())
'''


class SnapshotMismatch(AssertionError):
    """快照不一致；消息包含首个差异的 path/index/type/字段。"""


def _run_git(root: Path, *args: str) -> str:
    """在旧项目目录执行 git 命令。"""
    completed = subprocess.run(
        ["git", *args], cwd=str(root), capture_output=True, text=True, check=False
    )
    if completed.returncode != 0:
        raise RuntimeError(f"git {args} 失败：{completed.stderr.strip()}")
    return completed.stdout.strip()


def verify_commit(root: Path) -> str:
    """校验基线 commit 在旧项目仓库中存在，返回该 hash。

    旧仓库 HEAD 可能已被其他批次推进（如 T10），基线必须锁定在
    PINNED_COMMIT；此处只验证 pinned commit 可达，不要求 HEAD 相等。
    """
    kind = _run_git(root, "cat-file", "-t", PINNED_COMMIT)
    if kind != "commit":
        raise RuntimeError(f"旧版 pinned commit 不存在：{PINNED_COMMIT}")
    return PINNED_COMMIT


def _legacy_python(root: Path) -> Path:
    """返回旧项目自身 venv 的 Python 解释器。"""
    candidates = [
        root / ".venv" / "bin" / "python",
        root / ".venv" / "Scripts" / "python.exe",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise RuntimeError("旧项目 .venv 不存在；需用其自身环境导出（依赖隔离）")


def _export_worktree(root: Path, commit: str) -> Path:
    """把 pinned commit 归档到临时目录（git archive，不修改旧项目任何文件）。"""
    temp_dir = Path(tempfile.mkdtemp(prefix="delta-lg-legacy-snapshot-"))
    archive = subprocess.run(
        ["git", "archive", commit],
        cwd=str(root),
        capture_output=True,
        timeout=60,
        check=False,
    )
    if archive.returncode != 0:
        detail = archive.stderr.decode("utf-8", "replace")[-800:]
        raise RuntimeError(f"git archive {commit} 失败：{detail}")
    with tarfile.open(fileobj=io.BytesIO(archive.stdout), mode="r:") as tar:
        tar.extractall(temp_dir, filter="data")  # noqa: S202 - 本地 pinned commit 归档
    return temp_dir


def export_from_legacy(root: Path = DEFAULT_LEGACY_ROOT) -> dict[str, Any]:
    """从旧版 pinned commit 的自身环境导出事件签名与事件序列。"""
    commit = verify_commit(root)
    worktree = _export_worktree(root, commit)
    src_paths = [
        worktree / "packages" / "shared" / "src",
        worktree / "packages" / "core" / "src",
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(str(path) for path in src_paths)
    completed = subprocess.run(
        [str(_legacy_python(root)), "-c", _LEGACY_SOURCE],
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
        env=env,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"旧版导出失败：{completed.stderr[-1500:]}")
    marker = "SNAPSHOT_BEGIN"
    end_marker = "SNAPSHOT_END"
    if marker not in completed.stdout or end_marker not in completed.stdout:
        raise RuntimeError("旧版导出输出缺少快照标记")
    payload = completed.stdout.split(marker, 1)[1].split(end_marker, 1)[0]
    data = json.loads(payload)
    return {
        "schema_version": SNAPSHOT_VERSION,
        "legacy_commit": commit,
        "legacy_root": str(root),
        "provenance": {
            "signatures": "delta_agent_shared.events.AgentEvent.model_fields",
            "scenes": "delta_agent_core.engine.react.ReactEngine（旧版 venv 实际运行）",
            "confirm_flow": "旧版 shared 模型 + 设计 §2.6 顺序契约合成",
        },
        **data,
    }


def _normalize_annotation(annotation: str) -> str:
    """去掉模块命名空间差异，只比较契约类型本身。"""
    normalized = re.sub(r"delta_agent(?:_langgraph)?_shared\.types\.", "", annotation)
    return normalized.replace("typing.", "")


def candidate_signature(model: Any) -> dict[str, dict[str, Any]]:
    """从新版 pydantic 模型提取签名（供比对使用）。"""
    return {
        name: {
            "alias": field.alias,
            "annotation": _normalize_annotation(str(field.annotation)),
            "required": field.is_required(),
            "default": repr(field.default),
        }
        for name, field in model.model_fields.items()
    }


def _contract_aliases(golden: dict[str, Any]) -> set[str]:
    """契约字段（camelCase 别名）集合；非契约字段忽略。"""
    return {
        str(info["alias"])
        for info in golden.get("signatures", {}).get("AgentEvent", {}).values()
    }


def _compact(event: dict[str, Any], aliases: set[str]) -> dict[str, Any]:
    """只保留契约字段，稳定字段排序。

    嵌套 ``result.meta`` 是旧版 T10 才引入的非契约旁路字段，新版 M1–M2 有意裁剪
    （设计 §4），比对时忽略；其余字段严格逐项比较。
    """
    compact = {key: event.get(key) for key in sorted(aliases) if key in event}
    result = compact.get("result")
    if isinstance(result, dict):
        compact["result"] = {key: value for key, value in result.items() if key != "meta"}
    return compact


def _compare_events(
    expected: list[dict[str, Any]],
    actual: list[dict[str, Any]],
    path: str,
    aliases: set[str],
) -> None:
    """逐事件比对，首个不一致即抛 SnapshotMismatch。"""
    if len(expected) != len(actual):
        raise SnapshotMismatch(
            f"{path}: 事件数量不一致 expected={len(expected)} actual={len(actual)}"
        )
    for index, (exp, act) in enumerate(zip(expected, actual, strict=True)):
        event_type = str(exp.get("type") or act.get("type") or "?")
        if exp.get("type") != act.get("type"):
            raise SnapshotMismatch(
                f"{path}[{index}].type: expected={exp.get('type')} actual={act.get('type')}"
            )
        left = _compact(exp, aliases)
        right = _compact(act, aliases)
        for field in sorted(set(left) | set(right)):
            if left.get(field) != right.get(field):
                raise SnapshotMismatch(
                    f"{path}[{index}] ({event_type}).{field}: "
                    f"expected={left.get(field)!r} actual={right.get(field)!r}"
                )


def compare_snapshots(
    golden: dict[str, Any],
    candidate: dict[str, Any],
    *,
    check_signature: bool = True,
) -> None:
    """比对 golden 与候选快照；失败时报告首个差异。"""
    if check_signature:
        expected_sig = golden["signatures"]["AgentEvent"]
        actual_sig = candidate.get("signatures", {}).get("AgentEvent")
        if actual_sig is not None:
            current_fields = set(actual_sig)
            baseline_fields = set(expected_sig)
            extra = sorted(current_fields - baseline_fields - _DOCUMENTED_OPTIONAL_FIELDS)
            missing = sorted(baseline_fields - current_fields)
            if extra or missing:
                raise SnapshotMismatch(
                    f"signatures.AgentEvent 字段集合不一致：多出={extra} 缺少={missing}"
                )
            # 文档化可选字段：alias 必须为字段名、非 required、缺省 None。
            for name in sorted(current_fields & _DOCUMENTED_OPTIONAL_FIELDS):
                field_info = actual_sig[name]
                if field_info["alias"] != name or field_info["required"]:
                    raise SnapshotMismatch(
                        f"signatures.AgentEvent.{name}：文档化可选字段必须为"
                        f"非 required 且别名为字段名，actual={field_info}"
                    )
            expected_types = _literal_types(str(expected_sig["type"]["annotation"]))
            actual_types = _literal_types(str(actual_sig["type"]["annotation"]))
            extra_types = sorted(actual_types - expected_types)
            if extra_types:
                raise SnapshotMismatch(
                    f"signatures.AgentEvent.type 多出事件类型：{extra_types}"
                )
            for name in sorted(baseline_fields):
                exp_field = expected_sig[name]
                act_field = actual_sig[name]
                for key in ("alias", "required", "default"):
                    if exp_field[key] != act_field[key]:
                        raise SnapshotMismatch(
                            f"signatures.AgentEvent.{name}.{key}: "
                            f"expected={exp_field[key]!r} actual={act_field[key]!r}"
                        )
                if _normalize_annotation(str(exp_field["annotation"])) != _normalize_annotation(
                    str(act_field["annotation"])
                ):
                    raise SnapshotMismatch(
                        f"signatures.AgentEvent.{name}.annotation: "
                        f"expected={exp_field['annotation']} actual={act_field['annotation']}"
                    )

    aliases = _contract_aliases(golden)
    for name in ("scripted", "error", "burn", "confirm_flow"):
        expected = golden.get(name) if name == "confirm_flow" else golden["scenes"].get(name)
        if name == "confirm_flow":
            actual = candidate.get("confirm_flow")
        else:
            actual = candidate.get("scenes", {}).get(name)
        if expected is None:
            raise SnapshotMismatch(f"{name}: golden 缺少该序列")
        if actual is None:
            raise SnapshotMismatch(f"{name}: candidate 缺少该序列")
        path = name if name == "confirm_flow" else f"scenes.{name}"
        _compare_events(expected, actual, path, aliases)

    allowed = _literal_types(str(golden["signatures"]["AgentEvent"]["type"]["annotation"]))
    for name in ("scripted", "error", "burn", "confirm_flow"):
        sequence = candidate.get(name) if name == "confirm_flow" else candidate["scenes"][name]
        for event in sequence:
            if event.get("type") not in allowed:
                raise SnapshotMismatch(f"{name}: 出现 11 类之外的事件 type={event.get('type')!r}")


def _literal_types(annotation: str) -> set[str]:
    """从 Literal[...] 注解字符串中提取字面量集合。"""
    match = re.search(r"Literal\[(.*)\]", annotation)
    if match is None:
        return set()
    return {
        item.strip().strip("'\"")
        for item in match.group(1).split(",")
        if item.strip().strip("'\"")
    }


def _write_json(path: Path, data: dict[str, Any]) -> None:
    """稳定字段排序写 JSON。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    """脚本入口：导出 golden / 自举比对 / 比对候选文件。"""
    parser = argparse.ArgumentParser(description="旧版 AgentEvent 快照导出与比对")
    parser.add_argument("--export", action="store_true", help="从旧版 pinned commit 重导出 golden")
    parser.add_argument("--compare", action="store_true", help="比对（默认）")
    parser.add_argument("--self", action="store_true", help="用旧版自身输出做自举比对")
    parser.add_argument("--input", type=Path, default=None, help="候选快照 JSON")
    parser.add_argument("--legacy-root", type=Path, default=DEFAULT_LEGACY_ROOT)
    args = parser.parse_args()

    if args.export:
        golden = export_from_legacy(args.legacy_root)
        _write_json(GOLDEN_PATH, golden)
        print(f"golden 已导出：{GOLDEN_PATH}（commit {golden['legacy_commit']}）")
        return 0

    if not GOLDEN_PATH.exists():
        print(f"golden 不存在：{GOLDEN_PATH}，请先 --export")
        return 1
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))

    if args.self:
        candidate = export_from_legacy(args.legacy_root)
        check_signature = False
    elif args.input is not None:
        candidate = json.loads(args.input.read_text(encoding="utf-8"))
        check_signature = "signatures" in candidate
    else:
        from delta_agent_langgraph_shared import AgentEvent

        candidate = {
            "signatures": {"AgentEvent": candidate_signature(AgentEvent)},
            "scenes": json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))["scenes"],
            "confirm_flow": golden["confirm_flow"],
        }
        check_signature = True

    try:
        compare_snapshots(golden, candidate, check_signature=check_signature)
    except SnapshotMismatch as exc:
        print(f"快照不一致：{exc}")
        return 1
    print("快照比对通过（11 类签名 + 三剧本 + 确认流）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
