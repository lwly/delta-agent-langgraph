"""mcp —— MCP 接入（config 读写 / attach 常驻会话桥接）。"""

from .attach import (
    McpAgentTool,
    McpToolHost,
    connection_from_config,
    decrypt_mcp_headers,
    mcp_tool_name,
)
from .config import (
    McpConfigFile,
    McpServerConfig,
    Scope,
    load_mcp_config,
    read_mcp_config_file,
    save_mcp_config,
)

__all__ = [
    "McpAgentTool",
    "McpConfigFile",
    "McpServerConfig",
    "McpToolHost",
    "Scope",
    "connection_from_config",
    "decrypt_mcp_headers",
    "load_mcp_config",
    "mcp_tool_name",
    "read_mcp_config_file",
    "save_mcp_config",
]
