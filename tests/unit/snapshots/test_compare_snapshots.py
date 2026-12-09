"""T14 验收：① commit 真实可重导出；② 旧版自举全绿；③ 改字段定位；④ 多 type 失败。"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from scripts.compare_event_snapshots import (
    PINNED_COMMIT,
    SNAPSHOT_VERSION,
    SnapshotMismatch,
    candidate_signature,
    compare_snapshots,
    export_from_legacy,
    verify_commit,
)

from delta_agent_langgraph_shared import AgentEvent


def test_pinned_commit_matches_legacy_head(
    golden_snapshot: dict[str, Any], legacy_root: Path
) -> None:
    """基线 commit 必须在旧仓库可达；HEAD 可已被其它批次推进（用 git archive 锁定基线）。"""
    if not (legacy_root / ".git").exists():
        pytest.skip("旧版仓库不可用；基线来自文档记录的 pinned commit")
    commit = verify_commit(legacy_root)
    assert commit == PINNED_COMMIT == golden_snapshot["legacy_commit"]
    assert golden_snapshot["schema_version"] == SNAPSHOT_VERSION


def test_schema_declares_eleven_event_types(snapshot_schema: dict[str, Any]) -> None:
    types = snapshot_schema["$defs"]["event"]["properties"]["type"]["enum"]
    assert len(types) == 11
    assert types == list(AgentEvent.model_fields["type"].annotation.__args__)  # type: ignore[attr-defined]


def test_golden_scene_sequences(golden_snapshot: dict[str, Any]) -> None:
    assert [event["type"] for event in golden_snapshot["scenes"]["scripted"]] == [
        "tool_call_start", "tool_result", "text_delta", "usage_summary", "done",
    ]
    assert [event["type"] for event in golden_snapshot["scenes"]["error"]] == [
        "error", "text_delta", "usage_summary", "done",
    ]
    assert [event["type"] for event in golden_snapshot["scenes"]["burn"]] == [
        "tool_call_start", "tool_result", "budget_warning", "text_delta",
        "usage_summary", "done",
    ]
    assert [event["type"] for event in golden_snapshot["confirm_flow"]] == [
        "tool_call_start", "confirm_request", "tool_result", "usage_summary", "done",
    ]


def test_current_agent_event_signature_matches_golden(golden_snapshot: dict[str, Any]) -> None:
    candidate = {
        "signatures": {"AgentEvent": candidate_signature(AgentEvent)},
        "scenes": golden_snapshot["scenes"],
        "confirm_flow": golden_snapshot["confirm_flow"],
    }
    compare_snapshots(golden_snapshot, candidate)


def test_legacy_self_baseline_is_green(golden_snapshot: dict[str, Any], legacy_root: Path) -> None:
    """② 旧版自身输出跑比对全绿（需旧版 .venv；缺失则跳过）。"""
    if not (legacy_root / ".venv").exists():
        pytest.skip("旧版 .venv 不可用，无法自举导出")
    exported = export_from_legacy(legacy_root)
    compare_snapshots(golden_snapshot, exported, check_signature=False)


def test_mutated_field_reports_index_type_and_field(golden_snapshot: dict[str, Any]) -> None:
    """③ 人为改一字段 → fail 并定位到 index/type/field。"""
    candidate = copy.deepcopy(golden_snapshot)
    candidate["scenes"]["scripted"][2]["text"] = "人为篡改"
    with pytest.raises(SnapshotMismatch) as exc_info:
        compare_snapshots(golden_snapshot, candidate, check_signature=False)
    message = str(exc_info.value)
    assert "scenes.scripted[2]" in message
    assert "(text_delta).text" in message
    assert "人为篡改" in message


def test_extra_event_type_is_rejected(golden_snapshot: dict[str, Any]) -> None:
    """④ AgentEvent 多出任何 type → fail。"""
    candidate = copy.deepcopy(golden_snapshot)
    candidate["signatures"]["AgentEvent"]["type"]["annotation"] = candidate[
        "signatures"
    ]["AgentEvent"]["type"]["annotation"].replace("'done'", "'done', 'new_event'")
    with pytest.raises(SnapshotMismatch) as exc_info:
        compare_snapshots(golden_snapshot, candidate)
    assert "多出事件类型" in str(exc_info.value)
    assert "new_event" in str(exc_info.value)


def test_candidate_snapshot_file_roundtrip(
    golden_snapshot: dict[str, Any], tmp_path: Path
) -> None:
    """候选快照可落盘再由比对脚本读取（稳定字段排序）。"""
    candidate = tmp_path / "candidate.json"
    candidate.write_text(
        json.dumps(golden_snapshot, ensure_ascii=False, sort_keys=True), encoding="utf-8"
    )
    reloaded = json.loads(candidate.read_text(encoding="utf-8"))
    compare_snapshots(golden_snapshot, reloaded, check_signature=False)
