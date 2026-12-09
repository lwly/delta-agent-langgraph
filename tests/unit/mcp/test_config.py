"""mcp.json 配置读写单元测试（T07）：CRUD 往返 / 层级合并 / 损坏容错 / 校验器。"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from delta_agent_langgraph_core.mcp.config import (
    McpServerConfig,
    load_mcp_config,
    read_mcp_config_file,
    save_mcp_config,
)
from delta_agent_langgraph_shared import DeltaError


def make_cfg(name: str) -> McpServerConfig:
    """便捷构造 stdio 配置。"""
    return McpServerConfig(command="uvx", args=["mcp-server-" + name], env={"K": "V"})


def test_config_roundtrip(home: Path) -> None:
    """save → read 单作用域往返（camelCase 落盘）。"""
    servers = {"e2e": make_cfg("e2e")}
    written = save_mcp_config(servers, "global")
    assert written == home / ".delta-lg" / "mcp.json"
    raw = json.loads(written.read_text())
    assert raw["mcpServers"]["e2e"]["command"] == "uvx"
    assert raw["mcpServers"]["e2e"]["timeoutMs"] is None
    assert read_mcp_config_file("global")["e2e"].args == ["mcp-server-e2e"]


def test_atomic_write_no_tmp_left(home: Path) -> None:
    """保存后不残留 .tmp 文件。"""
    save_mcp_config({"e2e": make_cfg("e2e")}, "global")
    assert not (home / ".delta-lg" / "mcp.json.tmp").exists()


def test_load_merges_project_over_global(home: Path, tmp_path: Path) -> None:
    """层级合并：项目级同名覆盖全局；不同名并存。"""
    save_mcp_config({"e2e": make_cfg("e2e"), "shared": make_cfg("global-shared")}, "global")
    save_mcp_config(
        {"shared": McpServerConfig(url="http://127.0.0.1:9/mcp")},
        "project",
        project_root=str(tmp_path),
    )
    merged = load_mcp_config(str(tmp_path))
    assert set(merged) == {"e2e", "shared"}
    assert merged["shared"].url == "http://127.0.0.1:9/mcp"  # 项目级覆盖
    assert merged["e2e"].command == "uvx"  # 全局保留


def test_load_without_project_root_only_global(home: Path) -> None:
    """project_root=None → 只读全局。"""
    save_mcp_config({"e2e": make_cfg("e2e")}, "global")
    assert set(load_mcp_config()) == {"e2e"}


def test_missing_file_returns_empty(home: Path) -> None:
    """缺失 mcp.json → 空配置（正常态）。"""
    assert load_mcp_config() == {}


def test_corrupted_file_raises(home: Path) -> None:
    """文件级 JSON 损坏 → DeltaError（调用方决定降级）。"""
    (home / ".delta-lg").mkdir()
    (home / ".delta-lg" / "mcp.json").write_text("{broken!!")
    with pytest.raises(DeltaError, match="mcp 配置解析失败"):
        load_mcp_config()


def test_non_object_top_level_raises(home: Path) -> None:
    """顶层非对象 → DeltaError。"""
    (home / ".delta-lg").mkdir()
    (home / ".delta-lg" / "mcp.json").write_text("[1,2]")
    with pytest.raises(DeltaError, match="顶层必须是对象"):
        load_mcp_config()


def test_invalid_entries_skipped(home: Path, caplog: pytest.LogCaptureFixture) -> None:
    """缺 command/url 的非法条目跳过（warning），合法条目保留。"""
    (home / ".delta-lg").mkdir()
    (home / ".delta-lg" / "mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "bad": {"args": ["x"]},
                    "good": {"command": "uvx", "args": ["srv"]},
                }
            }
        )
    )
    with caplog.at_level(logging.WARNING, logger="delta_agent_langgraph_core.mcp"):
        merged = load_mcp_config()
    assert set(merged) == {"good"}
    assert any("bad" in rec.message for rec in caplog.records)


def test_validator_command_and_url_exclusive() -> None:
    """command 与 url 二选一：都缺/都有均 ValueError。"""
    with pytest.raises(ValueError, match="缺少 command"):
        McpServerConfig(args=["x"])
    with pytest.raises(ValueError, match="只能声明"):
        McpServerConfig(command="uvx", url="http://127.0.0.1:9/mcp")


def test_http_config_roundtrip(home: Path) -> None:
    """http 配置（url + headers + timeoutMs）往返。"""
    cfg = McpServerConfig(
        url="https://mcp.example.com/mcp", headers={"Authorization": "x"}, timeout_ms=5000
    )
    save_mcp_config({"remote": cfg}, "global")
    loaded = read_mcp_config_file("global")["remote"]
    assert loaded.url == "https://mcp.example.com/mcp"
    assert loaded.headers == {"Authorization": "x"}
    assert loaded.timeout_ms == 5000


def test_project_scope_requires_root(home: Path) -> None:
    """项目级读写缺 project_root → DeltaError。"""
    with pytest.raises(DeltaError, match="项目根目录"):
        save_mcp_config({}, "project", project_root=None)
