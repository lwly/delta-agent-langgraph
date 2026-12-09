"""MCP 工具接入（langchain-mcp-adapters + 改名桥接 + 常驻会话）。

本模块的「接入」指的是把 MCP 服务器暴露的工具桥接进 ToolRegistry 并保持
会话生命周期，不是 MCP 配置读写（见 config.py）或工具权限判定（见
tools/permissions.py —— 未登记 MCP 工具按 exec 档，§8 红线 7）。

两个关键适配（spike 结论 + 设计 §3 L348–351 / §10 R13 L903）：

1. **改名桥接**：adapters ``tool_name_prefix=True`` 生成 ``<server>_<tool>``
   （单下划线），与本仓契约 ``mcp__<server>__<tool>``（双下划线）不符 →
   用 ``BaseTool.model_copy(update={"name": ...})`` 改名后包一层 AgentTool；
2. **常驻会话**：``MultiServerMCPClient.get_tools()`` 每次调用新建会话
   （stdio 会反复拉起子进程，违反 R13）→ 改用 ``client.session(name)``
   上下文经 AsyncExitStack 常驻，工具一次加载、跨轮复用。
"""

from __future__ import annotations

import logging
from contextlib import AsyncExitStack
from typing import Any

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from pydantic import BaseModel

from delta_agent_langgraph_shared import DeltaError

from ..providers.keystore import KeyStore
from ..tools.base import AgentTool, ToolContext, fail, ok
from .config import McpServerConfig

logger = logging.getLogger("delta_agent_langgraph_core.mcp")

__all__ = [
    "McpAgentTool",
    "McpToolHost",
    "connection_from_config",
    "decrypt_mcp_headers",
    "mcp_tool_name",
]


def mcp_tool_name(server: str, tool: str) -> str:
    """MCP 工具契约名：``mcp__<server>__<tool>``（双下划线分段）。"""
    return f"mcp__{server}__{tool}"


def decrypt_mcp_headers(headers: dict[str, str] | None) -> dict[str, str]:
    """连接前解密 headers：``enc:v1:`` 密文走 KeyStore，明文原样通过。

    解密失败抛 ``DeltaError``（密文可能来自其他机器）；明文不落日志。
    """
    if not headers:
        return {}
    keystore = KeyStore()
    out: dict[str, str] = {}
    for key, value in headers.items():
        if value.startswith("enc:v1:"):
            plain = keystore.decrypt(value)
            if not plain:
                raise DeltaError(
                    f"mcp header「{key}」解密失败：密文可能来自其他机器，"
                    "请用 delta-lg mcp add 重新配置该 header",
                    code="mcp_header_decrypt",
                )
            out[key] = plain
        else:
            out[key] = value
    return out


def connection_from_config(cfg: McpServerConfig) -> dict[str, Any]:
    """McpServerConfig → adapters Connection dict（stdio / streamable_http）。

    headers 的 ``enc:v1:`` 密文在此解密（连接期），明文不落日志。
    """
    if cfg.url:
        connection: dict[str, Any] = {
            "transport": "streamable_http",
            "url": cfg.url,
        }
        if cfg.headers:
            connection["headers"] = decrypt_mcp_headers(cfg.headers)
        if cfg.timeout_ms:
            connection["timeout"] = cfg.timeout_ms / 1000
        return connection
    return {
        "transport": "stdio",
        "command": cfg.command or "",
        "args": list(cfg.args),
        "env": dict(cfg.env) if cfg.env else None,
    }


def _schema_of(base_tool: Any) -> dict[str, Any]:
    """BaseTool args_schema → JSON Schema dict（registry required 校验口径）。"""
    schema = getattr(base_tool, "args_schema", None)
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        generated: dict[str, Any] = schema.model_json_schema()
        generated.setdefault("type", "object")
        return generated
    raw = getattr(base_tool, "args", None)
    if isinstance(raw, dict) and raw:
        return {"type": "object", "properties": dict(raw)}
    return {"type": "object", "properties": {}}


def _blocks_to_text(result: Any) -> str:
    """adapters 返回值归一：str 直通；content-block 列表抽取 text 段；其余 str()。"""
    if isinstance(result, str):
        return result
    if isinstance(result, list):
        parts: list[str] = []
        for block in result:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            else:
                parts.append(str(block))
        return "\n".join(part for part in parts if part)
    return str(result)


class McpAgentTool(AgentTool):
    """MCP 工具的 AgentTool 适配层（改名桥接 + 统一 fail 不抛出语义）。"""

    def __init__(self, server: str, base_tool: Any) -> None:
        self._server = server
        self._base = base_tool.model_copy(
            update={"name": mcp_tool_name(server, base_tool.name)}
        )
        self.name = self._base.name
        self.description = base_tool.description or ""
        self.schema = _schema_of(base_tool)
        # danger 保持 safe：权限档由 TOOL_CAPABILITY 未登记回退 exec（§8 红线 7）
        self.danger = "safe"

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> Any:
        """执行 MCP 工具：经常驻 session 调用，异常归一为 ok=False（不中断主循环）。"""
        del ctx
        try:
            result = await self._base.ainvoke(args)
        except Exception as exc:  # noqa: BLE001 - 自愈约定：失败文本回喂模型
            return fail(f"mcp tool {self.name} failed: {exc}")
        return ok(_blocks_to_text(result) or "（空结果）")


class McpToolHost:
    """MCP 会话宿主：常驻 session + 工具桥接 + 统一关闭（生命周期挂 AgentService）。

    单服务器连接失败不阻塞其余服务器（R13/启动健壮性），错误经返回值与
    logger 上报（不新增 AgentEvent 事件类型 —— 红线）。
    """

    def __init__(
        self,
        registry: Any,
        configs: dict[str, McpServerConfig],
    ) -> None:
        self._registry = registry
        self._configs = dict(configs)
        self._stack: AsyncExitStack | None = None
        self._tools_by_server: dict[str, list[str]] = {}

    async def attach(self) -> dict[str, str]:
        """建立全部常驻会话并桥接工具；返回 ``{server: error}``（仅失败项）。

        attach 自身**不抛出**任何服务器级异常（R13/启动健壮性契约：单服务器
        失败不阻塞其余，run 降级继续）：connection 构建（含 header 解密）与
        session 进入均按服务器粒度捕获，错误只进返回值与 logger。
        """
        # 1) 逐服务器构建 connection dict：header 解密失败等配置级错误
        #    同样按「单服务器失败」归入 errors，不逃出 attach。
        connections: dict[str, dict[str, Any]] = {}
        errors: dict[str, str] = {}
        for name, cfg in self._configs.items():
            try:
                connections[name] = connection_from_config(cfg)
            except Exception as exc:  # noqa: BLE001 - 单服务器故障不阻塞启动
                errors[name] = str(exc)
                logger.warning("mcp server %s attach failed: %s", name, exc)
        # 重复 attach 语义：先关闭旧 stack，避免旧常驻会话泄漏
        # （否则 aclose 只关最新 stack，旧 session 句柄/子进程悬挂）。
        if self._stack is not None:
            old_stack, self._stack = self._stack, None
            await old_stack.aclose()
        stack = AsyncExitStack()
        try:
            client = MultiServerMCPClient(connections)
        except Exception as exc:  # noqa: BLE001 - 客户端构建失败 → 全部剩余服务器报错
            for name in connections:
                errors[name] = str(exc)
                logger.warning("mcp server %s attach failed: %s", name, exc)
            self._stack = stack
            return errors
        for name in connections:
            try:
                session = await stack.enter_async_context(client.session(name))
                base_tools = await load_mcp_tools(session, server_name=name)
                registered: list[str] = []
                for base_tool in base_tools:
                    tool = McpAgentTool(name, base_tool)
                    if self._registry.get(tool.name) is None:
                        self._registry.register(tool)
                    registered.append(tool.name)
                self._tools_by_server[name] = registered
            except Exception as exc:  # noqa: BLE001 - 单服务器故障不阻塞启动
                errors[name] = str(exc)
                logger.warning("mcp server %s attach failed: %s", name, exc)
        self._stack = stack
        return errors

    async def aclose(self) -> None:
        """关闭全部常驻会话（stdio 子进程随之退出）。"""
        if self._stack is not None:
            stack, self._stack = self._stack, None
            await stack.aclose()
        self._tools_by_server.clear()

    def tool_names(self, server: str) -> list[str]:
        """某服务器已桥接的工具契约名（attach 后有效）。"""
        return list(self._tools_by_server.get(server, []))
