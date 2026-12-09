"""E2E：`delta-lg models` 五子命令全链路（respx 拦截，零真实网络）。

覆盖：add（非交互必填 --key）→ list（掩码）→ set-default → test（1-token 探测）
→ remove；models.json 不落明文；非交互缺 --key 报错退出码 1。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import respx
from typer.testing import CliRunner

from delta_agent_langgraph_cli.main import app
from delta_agent_langgraph_cli.runtime import RunOptions, build_model
from delta_agent_langgraph_core.llm.fake import FakeChatModel

runner = CliRunner()

_ADD = [
    "models", "add", "deepseek",
    "--vendor", "deepseek",
    "--model", "deepseek-chat",
    "--key", "sk-e2e-secret-1234",
]


def read_models_json(home: Path) -> dict[str, Any]:
    """读隔离 HOME 下的 models.json。"""
    return json.loads((home / ".delta-lg" / "models.json").read_text())


def test_add_then_list_masks_key(home: Path) -> None:
    """add 落盘 + list 掩码展示；明文不出现在 models.json 与 stdout。"""
    result = runner.invoke(app, _ADD)
    assert result.exit_code == 0, result.output
    assert "已保存 Provider deepseek" in result.output

    raw = read_models_json(home)
    assert raw["providers"][0]["apiKey"].startswith("enc:v1:")
    assert "sk-e2e-secret-1234" not in (home / ".delta-lg" / "models.json").read_text()

    listed = runner.invoke(app, ["models", "list"])
    assert listed.exit_code == 0
    assert "deepseek" in listed.output
    assert "sk-e2e-secret-1234" not in listed.output
    assert "…" in listed.output  # 掩码省略号（sk-e2e…1234）


def test_add_requires_key_in_non_interactive(home: Path) -> None:
    """非交互环境缺 --key → 退出码 1 且不阻塞。"""
    result = runner.invoke(app, ["models", "add", "deepseek", "--vendor", "deepseek"])
    assert result.exit_code == 1
    assert "非交互环境需显式提供 --key" in result.output
    assert not (home / ".delta-lg" / "models.json").exists()


def test_add_unknown_vendor_fails(home: Path) -> None:
    """未知 vendor → 退出码 1 提示可选列表。"""
    result = runner.invoke(
        app, ["models", "add", "ghost", "--vendor", "gemini", "--key", "sk-x"]
    )
    assert result.exit_code == 1
    assert "未知 vendor" in result.output


def test_set_default_then_remove_with_fallback(home: Path) -> None:
    """set-default 独占默认位；remove 默认后回退给剩余 Provider。"""
    assert runner.invoke(app, _ADD).exit_code == 0
    assert runner.invoke(
        app,
        ["models", "add", "openai", "--vendor", "openai", "--key", "sk-openai-key"],
    ).exit_code == 0

    result = runner.invoke(app, ["models", "set-default", "deepseek"])
    assert result.exit_code == 0
    assert "默认 Provider 已切换为 deepseek" in result.output

    raw = read_models_json(home)
    defaults = {p["id"]: p["default"] for p in raw["providers"]}
    assert defaults == {"deepseek": True, "openai": False}

    assert runner.invoke(app, ["models", "remove", "deepseek"]).exit_code == 0
    raw = read_models_json(home)
    assert [p["id"] for p in raw["providers"]] == ["openai"]
    assert raw["providers"][0]["default"] is True

    # 二次删除 → 退出码 1
    result = runner.invoke(app, ["models", "remove", "deepseek"])
    assert result.exit_code == 1
    assert "未找到 provider: deepseek" in result.output


def test_set_default_unknown_provider_fails(home: Path) -> None:
    """set-default 未配置 id → 退出码 1。"""
    result = runner.invoke(app, ["models", "set-default", "ghost"])
    assert result.exit_code == 1
    assert "未找到 provider" in result.output


@respx.mock
def test_models_test_probe_ok(home: Path) -> None:
    """models test：respx 拦截 1-token 探测 → 连通正常（Key 不出现在输出）。"""
    respx.post("https://api.deepseek.com/v1/chat/completions").respond(
        json={"choices": [{"message": {"content": "OK"}}]}
    )
    assert runner.invoke(app, _ADD).exit_code == 0

    result = runner.invoke(app, ["models", "test", "deepseek"])
    assert result.exit_code == 0, result.output
    assert "✓ deepseek 连通正常" in result.output
    assert "sk-e2e-secret-1234" not in result.output


@respx.mock
def test_models_test_probe_http_error(home: Path) -> None:
    """models test：上游 401 → 退出码 1，detail 含 HTTP 状态码。"""
    respx.post("https://api.deepseek.com/v1/chat/completions").respond(status_code=401)
    assert runner.invoke(app, _ADD).exit_code == 0

    result = runner.invoke(app, ["models", "test", "deepseek"])
    assert result.exit_code == 1
    assert "✗ deepseek 连通失败" in result.output
    assert "401" in result.output
    assert "sk-e2e-secret-1234" not in result.output


def test_models_test_without_model_configured(home: Path) -> None:
    """models test：未配置默认模型 → 退出码 1 报缺模型（不发网络请求）。"""
    result = runner.invoke(
        app, ["models", "add", "deepseek", "--vendor", "deepseek", "--key", "sk-x"]
    )
    assert result.exit_code == 0
    result = runner.invoke(app, ["models", "test", "deepseek"])
    assert result.exit_code == 1
    assert "未配置默认模型" in result.output


# ── --provider flag 路径（必须经 resolve_model，不直接 factory.build）───────


def _clear_model_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """清空模型解析相关环境变量（隔离存储链判定）。"""
    for name in (
        "DASHSCOPE_API_KEY",
        "DEEPSEEK_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "DELTA_FAKE_PROVIDER",
        "DELTA_PROVIDER",
        "DELTA_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)


def test_provider_flag_uses_stored_config(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """回归（MVP 终检）：``--provider qwen`` + 存储条目 + 无 env Key → 存储生效。

    修复前 build_model 对显式 --provider 直接 ChatModelFactory.build，绕过
    resolve_model：存储密钥/模型不可达，vendor preset placeholder（qwen-plus）
    短路 → 运行时必然 401。
    """
    _clear_model_env(monkeypatch)
    assert runner.invoke(
        app,
        [
            "models", "add", "qwen", "--vendor", "qwen",
            "--model", "qwen-max-qa-custom",  # 与 preset 默认 qwen-plus 可区分
            "--key", "sk-real-stored-qwen-key",
        ],
    ).exit_code == 0
    model = build_model(RunOptions(provider="qwen"))
    assert type(model).__name__ == "ChatOpenAI"
    assert model.model_name == "qwen-max-qa-custom"  # 存储模型，非 preset 默认
    assert model.openai_api_key.get_secret_value() == "sk-real-stored-qwen-key"


def test_provider_flag_fake_mode(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``--provider fake:burn`` → FakeChatModel(burn)。

    DELTA_PROVIDER=fake:burn 与 --provider fake:burn 同一语法同一语义
    （修复前 flag 入口抛「未知 Provider」，入口行为不一致）。
    """
    _clear_model_env(monkeypatch)
    model = build_model(RunOptions(provider="fake:burn"))
    assert isinstance(model, FakeChatModel)
    assert model.mode == "burn"
