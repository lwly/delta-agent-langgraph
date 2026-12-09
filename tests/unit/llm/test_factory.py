"""T02 验收 ①②⑤：ChatAnthropic 映射、环境变量链、零密钥 Fake。"""

from __future__ import annotations

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

from delta_agent_langgraph_core.llm import ChatModelFactory, ModelConfig
from delta_agent_langgraph_core.llm.fake import FakeChatModel
from delta_agent_langgraph_shared import DeltaError

_KEY_ENV = (
    "ANTHROPIC_API_KEY",
    "DEEPSEEK_API_KEY",
    "DASHSCOPE_API_KEY",
    "OPENAI_API_KEY",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """每个测试清理 Provider 解析相关环境变量（隔离 CI 真实配置）。"""
    for key in (*_KEY_ENV, "DELTA_PROVIDER", "DELTA_MODEL", "DELTA_FAKE_PROVIDER"):
        monkeypatch.delenv(key, raising=False)


def test_build_anthropic_maps_model_base_url_max_tokens() -> None:
    model = ChatModelFactory.build(
        ModelConfig(
            "anthropic",
            model="claude-x",
            base_url="https://example.invalid/v1",
            max_tokens=64,
            api_key="test-key",
        )
    )
    assert isinstance(model, ChatAnthropic)
    assert model.model == "claude-x"
    assert model.max_tokens == 64
    assert model.anthropic_api_url == "https://example.invalid/v1"


def test_build_anthropic_without_key_uses_placeholder() -> None:
    model = ChatModelFactory.build(ModelConfig("anthropic"))
    assert isinstance(model, ChatAnthropic)
    assert model.model == "claude-sonnet-4-5"


def test_build_unknown_provider_raises() -> None:
    with pytest.raises(DeltaError, match="未知 Provider"):
        ChatModelFactory.build(ModelConfig("bogus"))


def test_from_env_fake_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DELTA_FAKE_PROVIDER", "burn")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-be-ignored")
    model = ChatModelFactory.from_env()
    assert isinstance(model, FakeChatModel)
    assert model.mode == "burn"


def test_from_env_explicit_id_order(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DELTA_PROVIDER", "fake:error")
    model = ChatModelFactory.from_env()
    assert isinstance(model, FakeChatModel)
    assert model.mode == "error"
    explicit = ChatModelFactory.from_env("fake:scripted")
    assert isinstance(explicit, FakeChatModel) and explicit.mode == "scripted"


def test_from_env_api_key_and_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    assert isinstance(ChatModelFactory.from_env(), ChatAnthropic)
    # T06：deepseek Key 也在探测链内（anthropic → deepseek → qwen → openai）
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    model = ChatModelFactory.from_env()
    assert isinstance(model, ChatOpenAI)
    assert model.model_name == "deepseek-chat"
    for name in _KEY_ENV:
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(DeltaError, match="未找到可用的 Provider"):
        ChatModelFactory.from_env()
