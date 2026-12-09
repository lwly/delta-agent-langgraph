"""ProviderRegistry 单元测试：models.json CRUD / 默认与启停 / 掩码 / 连通性测试。

安全红线断言：明文 Key 不落 models.json、不出现在任何展示/异常文本中。
连通性测试用 respx 拦截 httpx（零真实网络）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from delta_agent_langgraph_core.providers.keystore import KeyStore
from delta_agent_langgraph_core.providers.registry import (
    KNOWN_VENDORS,
    ProviderConfig,
    ProviderRegistry,
)
from delta_agent_langgraph_shared import ConfigDirs, DeltaError

_DEEPSEEK_URL = "https://api.deepseek.com/v1/chat/completions"
_ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"


def make_registry(home: Path) -> ProviderRegistry:
    """隔离 HOME 的 registry（keyring 已被 conftest 禁用 → 文件加密）。"""
    return ProviderRegistry(
        keystore=KeyStore(keyring_enabled=False, secret_path=home / "secret.key"),
        file=home / "models.json",
    )


def add_deepseek(reg: ProviderRegistry, *, key: str = "sk-ds-1234567890abcd") -> None:
    """便捷写入一条 deepseek 配置。"""
    reg.upsert(
        ProviderConfig(id="deepseek", vendor="openai-compatible", model="deepseek-chat"),
        key=key,
    )


# ── models.json 落盘 ────────────────────────────────────────────────────────


def test_upsert_persists_without_plaintext_key(home: Path) -> None:
    """add 后 models.json 存在且不含明文 Key；密文带 enc:v1: 前缀。"""
    reg = make_registry(home)
    add_deepseek(reg)
    raw: dict[str, Any] = json.loads((home / "models.json").read_text())
    assert raw["version"] == 1
    entry = raw["providers"][0]
    assert entry["id"] == "deepseek"
    assert entry["apiKey"].startswith("enc:v1:")
    assert "sk-ds-1234567890abcd" not in (home / "models.json").read_text()


def test_upsert_roundtrip_decrypt(home: Path) -> None:
    """CRUD 往返：upsert → stored_config → decrypted_key 还原明文。"""
    reg = make_registry(home)
    add_deepseek(reg)
    cfg = reg.stored_config("deepseek")
    assert cfg.vendor == "openai-compatible"
    assert cfg.model == "deepseek-chat"
    assert reg.decrypted_key(cfg) == "sk-ds-1234567890abcd"


def test_upsert_edit_keeps_key_when_omitted(home: Path) -> None:
    """编辑不留空 key 时沿用原密文（不要求重录）。"""
    reg = make_registry(home)
    add_deepseek(reg)
    original = reg.stored_config("deepseek").api_key
    reg.upsert(ProviderConfig(id="deepseek", vendor="openai-compatible", model="deepseek-reasoner"))
    edited = reg.stored_config("deepseek")
    assert edited.api_key == original
    assert edited.model == "deepseek-reasoner"
    assert reg.decrypted_key(edited) == "sk-ds-1234567890abcd"


def test_upsert_without_key_new_raises(home: Path) -> None:
    """新增 Provider 不提供 key → DeltaError（apiKey 不能为空）。"""
    reg = make_registry(home)
    with pytest.raises(DeltaError):
        reg.upsert(ProviderConfig(id="deepseek", vendor="openai-compatible"))


def test_load_corrupted_file_tolerated(home: Path) -> None:
    """models.json 损坏 → 空库容错（下次保存覆盖）。"""
    (home / "models.json").write_text("{not json!!")
    reg = make_registry(home)
    assert reg.list() == []
    add_deepseek(reg)
    assert [v.id for v in reg.list()] == ["deepseek"]


def test_load_wrong_version_tolerated(home: Path) -> None:
    """版本不符 → 空库容错。"""
    (home / "models.json").write_text(json.dumps({"version": 99, "providers": []}))
    reg = make_registry(home)
    assert reg.list() == []


# ── 掩码与默认/启停 ─────────────────────────────────────────────────────────


def test_list_masks_key(home: Path) -> None:
    """list 只给掩码，不给明文。"""
    reg = make_registry(home)
    add_deepseek(reg, key="sk-very-secret-value-1234")
    view = reg.list()[0]
    assert view.key_masked.startswith("sk-ver")
    assert view.key_masked.endswith("1234")
    assert "…" in view.key_masked
    assert "sk-very-secret-value-1234" not in view.key_masked


def test_mask_key_short() -> None:
    """短 Key 掩码前 2 位 + ****；空 Key 提示重录。"""
    assert ProviderRegistry.__module__  # import 健在
    from delta_agent_langgraph_core.providers.registry import mask_key

    assert mask_key("abc") == "ab****"
    assert mask_key("") == "（无法解密：请重新录入 Key）"


def test_set_default_exclusive(home: Path) -> None:
    """default 独占：set-default 后其它 Provider 的 default 被清掉。"""
    reg = make_registry(home)
    reg.upsert(ProviderConfig(id="openai", vendor="openai-compatible"), key="sk-openai")
    reg.upsert(ProviderConfig(id="deepseek", vendor="openai-compatible"), key="sk-deepseek")
    reg.set_default("openai")
    assert {v.id: v.default for v in reg.list()} == {"openai": True, "deepseek": False}
    reg.set_default("deepseek")
    assert {v.id: v.default for v in reg.list()} == {"openai": False, "deepseek": True}


def test_upsert_with_set_default(home: Path) -> None:
    """upsert(default=True) 独占默认位。"""
    reg = make_registry(home)
    reg.upsert(ProviderConfig(id="openai", vendor="openai-compatible"), key="sk-a")
    reg.upsert(
        ProviderConfig(id="deepseek", vendor="openai-compatible", default=True), key="sk-b"
    )
    assert [v.default for v in reg.list()] == [False, True]


def test_remove_default_fallback(home: Path) -> None:
    """删除默认 Provider → 默认位回退给第一个（启用的）Provider。"""
    reg = make_registry(home)
    reg.upsert(ProviderConfig(id="openai", vendor="openai-compatible"), key="sk-a")
    reg.upsert(ProviderConfig(id="deepseek", vendor="openai-compatible", default=True), key="sk-b")
    assert reg.remove("deepseek") is True
    views = reg.list()
    assert [v.id for v in views] == ["openai"]
    assert views[0].default is True
    assert reg.remove("deepseek") is False  # 二次删除 → False


def test_set_enabled_disable_default_fallback(home: Path) -> None:
    """禁用默认 Provider → 默认位回退给第一个启用的 Provider。"""
    reg = make_registry(home)
    reg.upsert(ProviderConfig(id="openai", vendor="openai-compatible"), key="sk-a")
    reg.upsert(ProviderConfig(id="deepseek", vendor="openai-compatible", default=True), key="sk-b")
    reg.set_enabled("deepseek", False)
    views = {v.id: v for v in reg.list()}
    assert views["deepseek"].enabled is False
    assert views["deepseek"].default is False
    assert views["openai"].default is True


def test_move_order(home: Path) -> None:
    """move 调整存储顺序（探测顺序跟随）。"""
    reg = make_registry(home)
    reg.upsert(ProviderConfig(id="openai", vendor="openai-compatible"), key="sk-a")
    reg.upsert(ProviderConfig(id="deepseek", vendor="openai-compatible"), key="sk-b")
    reg.move("deepseek", "up")
    assert [v.id for v in reg.list()] == ["deepseek", "openai"]
    reg.move("deepseek", "up")  # 已在顶部 → 无操作
    assert [v.id for v in reg.list()] == ["deepseek", "openai"]


def test_active_ids_default_first(home: Path) -> None:
    """active_ids：default 优先，其余按存储顺序；禁用者不出现。"""
    reg = make_registry(home)
    reg.upsert(ProviderConfig(id="openai", vendor="openai-compatible"), key="sk-a")
    reg.upsert(ProviderConfig(id="deepseek", vendor="openai-compatible", default=True), key="sk-b")
    reg.upsert(ProviderConfig(id="qwen", vendor="openai-compatible", enabled=False), key="sk-c")
    assert reg.active_ids() == ["deepseek", "openai"]


def test_move_unknown_raises(home: Path) -> None:
    """move/set_default 未找到 id → DeltaError。"""
    reg = make_registry(home)
    with pytest.raises(DeltaError):
        reg.move("ghost", "up")
    with pytest.raises(DeltaError):
        reg.set_default("ghost")


def test_decrypted_key_undecryptable_raises(home: Path) -> None:
    """密文损坏 → decrypted_key 报错且不泄露密文内容。"""
    reg = make_registry(home)
    add_deepseek(reg)
    cfg = reg.stored_config("deepseek")
    cfg.api_key = "enc:v1:broken:tag:data"
    with pytest.raises(DeltaError) as excinfo:
        reg.decrypted_key(cfg)
    assert "enc:v1" not in str(excinfo.value)


def test_known_vendors_table() -> None:
    """vendor 表：四家 id → 两类 vendor。"""
    assert KNOWN_VENDORS == {
        "anthropic": "anthropic",
        "openai": "openai-compatible",
        "deepseek": "openai-compatible",
        "qwen": "openai-compatible",
    }


# ── 连通性测试（respx 零真实网络）─────────────────────────────────────────


@respx.mock
def test_probe_chat_openai_compatible_ok(home: Path) -> None:
    """openai-compatible：POST {base}/chat/completions + Bearer 头，1-token。"""
    route = respx.post(_DEEPSEEK_URL).respond(
        json={"choices": [{"message": {"content": "OK"}}]}
    )
    reg = make_registry(home)
    add_deepseek(reg)
    import asyncio

    result = asyncio.run(reg.test("deepseek"))
    assert result.ok is True
    assert route.called
    request = route.calls[0].request
    assert request.headers["Authorization"] == "Bearer sk-ds-1234567890abcd"
    body = json.loads(request.content)
    assert body["max_tokens"] == 1
    assert body["model"] == "deepseek-chat"


@respx.mock
def test_probe_chat_anthropic_headers(home: Path) -> None:
    """anthropic：POST {base}/v1/messages + x-api-key / anthropic-version 头。"""
    route = respx.post(_ANTHROPIC_URL).respond(
        json={"content": [{"type": "text", "text": "OK"}]}
    )
    reg = make_registry(home)
    reg.upsert(
        ProviderConfig(
            id="anthropic", vendor="anthropic", model="claude-sonnet-4-5", default=True
        ),
        key="sk-ant-test-key",
    )
    import asyncio

    result = asyncio.run(reg.test("anthropic"))
    assert result.ok is True
    request = route.calls[0].request
    assert request.headers["x-api-key"] == "sk-ant-test-key"
    assert request.headers["anthropic-version"]
    assert json.loads(request.content)["max_tokens"] == 1


@respx.mock
def test_probe_chat_http_error(home: Path) -> None:
    """HTTP 401 → ok=False，detail 带 HTTP 状态码。"""
    respx.post(_DEEPSEEK_URL).respond(status_code=401, json={"error": "bad key"})
    reg = make_registry(home)
    add_deepseek(reg)
    import asyncio

    result = asyncio.run(reg.test("deepseek"))
    assert result.ok is False
    assert "401" in result.detail


@respx.mock
def test_probe_chat_network_error(home: Path) -> None:
    """网络异常 → ok=False，detail 含异常文本（不泄露 Key）。"""
    respx.post(_DEEPSEEK_URL).side_effect = httpx.ConnectError("conn refused")
    reg = make_registry(home)
    add_deepseek(reg)
    import asyncio

    result = asyncio.run(reg.test("deepseek"))
    assert result.ok is False
    assert "conn refused" in result.detail


def test_probe_no_model_configured(home: Path) -> None:
    """未配置默认模型 → 不发请求，报缺模型。"""
    reg = make_registry(home)
    reg.upsert(ProviderConfig(id="deepseek", vendor="openai-compatible"), key="sk-a")
    import asyncio

    result = asyncio.run(reg.test("deepseek"))
    assert result.ok is False
    assert "模型" in result.detail


def test_probe_undecryptable_key(home: Path) -> None:
    """Key 不可解密（密文损坏）→ 报错重录（detail 不含密文）。"""
    (home / "models.json").write_text(
        json.dumps(
            {
                "version": 1,
                "providers": [
                    {
                        "id": "deepseek",
                        "vendor": "openai-compatible",
                        "apiKey": "enc:v1:x:y:z",
                        "model": "deepseek-chat",
                        "enabled": True,
                        "default": True,
                    }
                ],
            }
        )
    )
    reg = make_registry(home)
    import asyncio

    result = asyncio.run(reg.test("deepseek"))
    assert result.ok is False
    assert "重新录入" in result.detail


def test_user_file_registered_models() -> None:
    """ConfigDirs 默认 models 路径与 registry 缺省一致。"""
    assert ConfigDirs.user_file("models").name == "models.json"
