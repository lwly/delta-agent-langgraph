"""ConfigDirs 隔离红线单测。

本模块的「隔离」指的是所有解析路径仅落 ``.delta-lg``，不产生也不读取
``.delta`` / ``.delta-py``，不是检查真实用户目录权限。
"""

from __future__ import annotations

from pathlib import Path

from delta_agent_langgraph_shared.config import DIR_NAME, FILES, ConfigDirs


def test_dir_name_and_file_registry() -> None:
    assert DIR_NAME == ".delta-lg"
    assert FILES["db"] == "agent.db"
    assert FILES["checkpoints"] == "checkpoints.db"
    assert FILES["models"] == "models.json"
    assert FILES["mcp"] == "mcp.json"
    assert FILES["secret_key"] == "secret.key"
    assert "checkpoints" in FILES


def test_paths_resolve_under_isolated_home(isolated_home: Path) -> None:
    assert ConfigDirs.user_dir() == isolated_home / ".delta-lg"
    assert ConfigDirs.db_path() == isolated_home / ".delta-lg" / "agent.db"
    assert ConfigDirs.secret_key_path() == isolated_home / ".delta-lg" / "secret.key"
    assert ConfigDirs.checkpoint_path() == isolated_home / ".delta-lg" / "checkpoints.db"
    assert ConfigDirs.user_file("models") == isolated_home / ".delta-lg" / "models.json"


def test_project_paths_are_scoped_to_given_root(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    assert ConfigDirs.project_dir(root) == root / ".delta-lg"
    assert ConfigDirs.project_file(root, "agent_md") == root / ".delta-lg" / "agent.md"
    assert ConfigDirs.project_file(root, "mcp") == root / ".delta-lg" / "mcp.json"


def test_no_legacy_or_ts_directory_is_created(isolated_home: Path, tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    paths = [
        ConfigDirs.user_dir(),
        ConfigDirs.project_dir(root),
        ConfigDirs.db_path(),
        ConfigDirs.checkpoint_path(),
        ConfigDirs.secret_key_path(),
        ConfigDirs.user_file("mcp"),
        ConfigDirs.project_file(root, "agent_md"),
    ]
    for path in paths:
        assert ".delta-lg" in path.parts
        assert ".delta-lg" not in path.parts[: path.parts.index(".delta-lg")]
        assert ".delta" not in path.parts
        assert ".delta-py" not in path.parts
        assert not path.exists()

    assert set(isolated_home.iterdir()) == set()
    assert set(root.iterdir()) == set()
