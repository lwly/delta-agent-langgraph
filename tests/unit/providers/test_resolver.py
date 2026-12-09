"""resolve_model 四级解析链单元测试（T06）：优先级与失败信息断言。

优先级：DELTA_FAKE_PROVIDER > 显式 id / DELTA_PROVIDER > Key 环境变量
（anthropic → deepseek → qwen → openai）> models.json 存储配置。
"""

from __future__ import annotations

import pytest

from delta_agent_langgraph_core.llm.fake import FakeChatModel
from delta_agent_langgraph_core.providers.keystore import KeyStore
from delta_agent_langgraph_core.providers.registry import ProviderConfig, ProviderRegistry
from delta_agent_langgraph_core.providers.resolver import resolve_model
from delta_agent_langgraph_shared import DeltaError


def make_registry(home) -> ProviderRegistry:
    """隔离 HOME 的 registry（keyring 已被 conftest 禁用）。"""
    return ProviderRegistry(
        keystore=KeyStore(keyring_enabled=False, secret_path=home / "secret.key"),
        file=home / "models.json",
    )


def add_provider(home, pid: str, model: str) -> None:
    """写入一条 openai-compatible 存储配置。"""
    make_registry(home).upsert(
        ProviderConfig(id=pid, vendor="openai-compatible", model=model, default=True),
        key=f"sk-{pid}-secret",
    )


def test_fake_provider_wins_over_everything(home, monkeypatch) -> None:
    """DELTA_FAKE_PROVIDER 最高优先：即使环境有 Key / 存储有配置也用 Fake。"""
    add_provider(home, "deepseek", "deepseek-chat")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-env")
    monkeypatch.setenv("DELTA_FAKE_PROVIDER", "scripted")
    assert isinstance(resolve_model(registry=make_registry(home)), FakeChatModel)


def test_explicit_fake_mode(home) -> None:
    """显式 id ``fake:burn`` → FakeChatModel(burn)。"""
    assert isinstance(resolve_model("fake:burn"), FakeChatModel)


def test_env_key_beats_storage_config(home, monkeypatch) -> None:
    """环境变量 Key 优先于 models.json 存储配置。"""
    add_provider(home, "deepseek", "deepseek-chat")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-env")
    built = resolve_model(registry=make_registry(home))
    assert type(built).__name__ == "ChatAnthropic"
    assert built.anthropic_api_key.get_secret_value() == "sk-ant-env"


def test_env_key_probe_order(home, monkeypatch) -> None:
    """无显式 id 时按 anthropic → deepseek → qwen → openai 探测环境 Key。"""
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-qwen-env")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-env")
    built = resolve_model(registry=make_registry(home))
    assert type(built).__name__ == "ChatOpenAI"
    assert built.model_name == "qwen-plus"
    assert built.openai_api_key.get_secret_value() == "sk-qwen-env"


def test_storage_config_used_when_no_env_key(home, monkeypatch) -> None:
    """无任何环境 Key → 走 models.json 存储配置（解密后构建，存储密钥生效）。"""
    for name in ("DEEPSEEK_API_KEY", "DASHSCOPE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    make_registry(home).upsert(
        ProviderConfig(
            id="deepseek", vendor="openai-compatible", model="deepseek-chat-qa-custom", default=True
        ),
        key="sk-deepseek-secret",
    )
    built = resolve_model(registry=make_registry(home))
    assert type(built).__name__ == "ChatOpenAI"
    # 存储模型名生效（与 preset 默认值 deepseek-chat 可区分，防绕过掩蔽）
    assert built.model_name == "deepseek-chat-qa-custom"
    assert built.openai_api_key.get_secret_value() == "sk-deepseek-secret"


def test_explicit_id_filters_storage_candidates(home, monkeypatch) -> None:
    """显式 id 只匹配同名存储配置（环境无该 Key 时）。"""
    for name in ("DEEPSEEK_API_KEY", "DASHSCOPE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    add_provider(home, "deepseek", "deepseek-chat")
    add_provider(home, "qwen", "qwen-max-qa-custom")
    built = resolve_model("qwen", registry=make_registry(home))
    assert type(built).__name__ == "ChatOpenAI"
    # 存储模型 + 存储密钥生效（不被 vendor preset 默认值/placeholder 短路）
    assert built.model_name == "qwen-max-qa-custom"
    assert built.openai_api_key.get_secret_value() == "sk-qwen-secret"


def test_explicit_vendor_prefers_storage_over_placeholder(home, monkeypatch) -> None:
    """QA Round 1 高危 Bug 回归：显式 vendor id 无环境 Key 时必须走存储链。

    修复前：from_env(explicit_id) 对 vendor 名用 placeholder Key 成功构建短路，
    返回 preset 默认模型 —— 存储密钥/模型被绕过（运行时必然 401）。
    """
    for name in ("DEEPSEEK_API_KEY", "DASHSCOPE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    add_provider(home, "qwen", "qwen-max-qa-custom")
    built = resolve_model("qwen", registry=make_registry(home))
    assert built.openai_api_key.get_secret_value() == "sk-qwen-secret"
    assert built.model_name == "qwen-max-qa-custom"


def test_delta_provider_env_uses_storage(home, monkeypatch) -> None:
    """DELTA_PROVIDER=<vendor> 同样走存储链（等价显式 id）。"""
    for name in (
        "DEEPSEEK_API_KEY",
        "DASHSCOPE_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "DELTA_PROVIDER",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DELTA_PROVIDER", "deepseek")
    make_registry(home).upsert(
        ProviderConfig(
            id="deepseek", vendor="openai-compatible", model="deepseek-chat-qa-custom", default=True
        ),
        key="sk-deepseek-secret",
    )
    built = resolve_model(registry=make_registry(home))
    assert built.model_name == "deepseek-chat-qa-custom"
    assert built.openai_api_key.get_secret_value() == "sk-deepseek-secret"


def test_explicit_vendor_storage_miss_falls_back_to_env_key(home, monkeypatch) -> None:
    """存储未命中但对应环境 Key 存在 → env 回退（对旧版的确认偏差）。"""
    for name in ("DEEPSEEK_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-qwen-env")
    add_provider(home, "deepseek", "deepseek-chat")  # wanted=qwen 时被过滤掉
    built = resolve_model("qwen", registry=make_registry(home))
    assert built.model_name == "qwen-plus"  # vendor 默认（无 DELTA_MODEL）
    assert built.openai_api_key.get_secret_value() == "sk-qwen-env"


def test_explicit_vendor_no_storage_no_env_key_raises(home, monkeypatch) -> None:
    """存储未命中且对应环境 Key 缺失 → 清晰 DeltaError（非 placeholder 延迟失败）。"""
    for name in ("DEEPSEEK_API_KEY", "DASHSCOPE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    add_provider(home, "deepseek", "deepseek-chat")  # wanted=qwen 不命中
    with pytest.raises(DeltaError, match="qwen"):
        resolve_model("qwen", registry=make_registry(home))


def test_all_fail_raises_with_hint(home, monkeypatch) -> None:
    """全链失败 → DeltaError 提示尝试顺序与 models add 指引。"""
    for name in ("DEEPSEEK_API_KEY", "DASHSCOPE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(DeltaError) as excinfo:
        resolve_model(registry=make_registry(home))
    message = str(excinfo.value)
    assert "anthropic/deepseek/qwen/openai" in message
    assert "models add" in message


def test_storage_failure_included_in_hint(home, monkeypatch) -> None:
    """存储配置存在但解密失败 → 错误信息带该 provider 的尝试记录。"""
    for name in ("DEEPSEEK_API_KEY", "DASHSCOPE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    (home / "models.json").write_text(
        '{"version":1,"providers":[{"id":"deepseek","vendor":"openai-compatible",'
        '"apiKey":"enc:v1:broken:x:y","model":"deepseek-chat","enabled":true,"default":true}]}'
    )
    with pytest.raises(DeltaError) as excinfo:
        resolve_model(registry=make_registry(home))
    assert "deepseek" in str(excinfo.value)
