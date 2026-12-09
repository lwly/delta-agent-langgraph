"""全局测试夹具：隔离 HOME/USERPROFILE，禁用 keyring，幂等 harness 注入。

本模块的「隔离」指的是把 ``Path.home()`` 指向 tmp_path 下的空目录，
不是修改系统用户目录或复用真实 ``~/.delta-lg/`` 配置。
"""

from __future__ import annotations

import importlib.util
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

_SNAPSHOT_DIR = Path(__file__).parent / "fixtures" / "snapshots"
_HARNESS_PATH = Path(__file__).parent / "fixtures" / "idempotency_harness.py"

_HARNESS_MODULE = None


def _harness_module() -> Any:
    """按文件路径加载幂等 harness 模块（tests/fixtures 非包，importlib 直载）。"""
    global _HARNESS_MODULE
    if _HARNESS_MODULE is None:
        spec = importlib.util.spec_from_file_location("idempotency_harness", _HARNESS_PATH)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _HARNESS_MODULE = module
    return _HARNESS_MODULE


@pytest.fixture
def idempotency_harness() -> Any:
    """D-1 幂等 harness 类（T13/T08 共用；返回 IdempotencyHarness 类本体）。"""
    return _harness_module().IdempotencyHarness


@pytest.fixture(autouse=True)
def isolated_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    """每个测试独占一个空 HOME，POSIX 用 HOME、Windows 用 USERPROFILE。"""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("PYTHON_KEYRING_BACKEND", "keyring.backends.null.Keyring")
    yield home


@pytest.fixture
def home(isolated_home: Path) -> Path:
    """isolated_home 的语义别名（providers/models 测试用）。"""
    return isolated_home


@pytest.fixture(scope="session")
def snapshot_dir() -> Path:
    """事件快照 golden / schema 所在目录（T14）。"""
    return _SNAPSHOT_DIR


@pytest.fixture(scope="session")
def golden_snapshot(snapshot_dir: Path) -> dict[str, Any]:
    """旧版 pinned commit 导出的 golden 快照。"""
    import json

    return json.loads((snapshot_dir / "golden.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def snapshot_schema(snapshot_dir: Path) -> dict[str, Any]:
    """快照 JSON Schema（T14）。"""
    import json

    return json.loads((snapshot_dir / "schema.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def legacy_root() -> Path:
    """旧版仓库根目录（只读参照；缺失时由具体测试跳过）。"""
    return Path(
        os.environ.get("DELTA_LEGACY_ROOT", "~/work/project/delta-agent-python")
    ).expanduser()
