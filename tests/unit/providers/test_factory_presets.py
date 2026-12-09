"""ChatModelFactory 四家 preset 单元测试（T06）：参数逐项断言，不发网络请求。"""

from __future__ import annotations

import pytest

from delta_agent_langgraph_core.llm.factory import (
    ENV_PROVIDER_KEYS,
    VENDOR_PRESETS,
    ChatModelFactory,
    ModelConfig,
)
from delta_agent_langgraph_shared import DeltaError


def test_vendor_presets_table() -> None:
    """preset 表对齐旧版 openai_compat.py：base_url 与默认模型。"""
    assert VENDOR_PRESETS == {
        "openai": ("https://api.openai.com/v1", "gpt-4o"),
        "deepseek": ("https://api.deepseek.com/v1", "deepseek-chat"),
        "qwen": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-plus"),
    }


def test_env_provider_keys_table() -> None:
    """环境变量约定：qwen 走 DASHSCOPED 系列。"""
    assert ENV_PROVIDER_KEYS["anthropic"] == ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL")
    assert ENV_PROVIDER_KEYS["openai"] == ("OPENAI_API_KEY", "OPENAI_BASE_URL")
    assert ENV_PROVIDER_KEYS["deepseek"] == ("DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL")
    assert ENV_PROVIDER_KEYS["qwen"] == ("DASHSCOPE_API_KEY", "DASHSCOPE_BASE_URL")


@pytest.mark.parametrize(
    "provider,model,base_url",
    [
        ("openai", "gpt-4o", "https://api.openai.com/v1"),
        ("deepseek", "deepseek-chat", "https://api.deepseek.com/v1"),
        ("qwen", "qwen-plus", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
    ],
)
def test_openai_compatible_presets(provider: str, model: str, base_url: str) -> None:
    """openai/deepseek/qwen 共用 ChatOpenAI(base_url=...)，默认模型与 base_url 正确。"""
    built = ChatModelFactory.build(ModelConfig(provider=provider, api_key="sk-test"))
    assert type(built).__name__ == "ChatOpenAI"
    assert built.model_name == model
    assert built.openai_api_base == base_url
    assert built.max_tokens == 4096
    key = built.openai_api_key
    assert key.get_secret_value() == "sk-test"


def test_explicit_model_overrides_preset_default() -> None:
    """显式 --model 覆盖 preset 默认模型。"""
    built = ChatModelFactory.build(
        ModelConfig(provider="deepseek", model="deepseek-reasoner", api_key="sk-x")
    )
    assert built.model_name == "deepseek-reasoner"


def test_explicit_base_url_overrides_preset() -> None:
    """显式 base_url（models.json 自定义网关）覆盖 preset。"""
    built = ChatModelFactory.build(
        ModelConfig(provider="deepseek", base_url="https://gw.example.com/v1", api_key="sk-x")
    )
    assert built.openai_api_base == "https://gw.example.com/v1"


def test_anthropic_preset_unchanged() -> None:
    """anthropic 路径保持 T02 行为：ChatAnthropic + 默认模型 + max_tokens。"""
    built = ChatModelFactory.build(ModelConfig(provider="anthropic", api_key="sk-ant"))
    assert type(built).__name__ == "ChatAnthropic"
    assert built.model == "claude-sonnet-4-5"
    assert built.max_tokens == 4096


def test_unknown_provider_raises() -> None:
    """未知 provider → DeltaError，提示可选列表。"""
    with pytest.raises(DeltaError) as excinfo:
        ChatModelFactory.build(ModelConfig(provider="gemini", api_key="sk-x"))
    assert "anthropic / openai / deepseek / qwen" in str(excinfo.value)


def test_env_base_url_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """DEEPSEEK_BASE_URL 环境变量覆盖 preset（models.json 未存 base_url 时生效）。"""
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://proxy.example.com/v1")
    built = ChatModelFactory.build(
        ModelConfig(provider="deepseek", api_key="sk-x")
    )
    assert built.openai_api_base == "https://proxy.example.com/v1"


def test_placeholder_key_when_no_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """无 Key（且环境无 DEEPSEEK_API_KEY）→ placeholder 占位（构建不报错，调用时才失败）。"""
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    built = ChatModelFactory.build(ModelConfig(provider="deepseek"))
    assert built.openai_api_key.get_secret_value() == "placeholder"
