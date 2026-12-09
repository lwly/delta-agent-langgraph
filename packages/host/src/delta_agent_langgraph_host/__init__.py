"""delta-agent-langgraph-host —— Web host（M4/T10）。

本包的「host」指的是把 core 的 11 类内部 ``AgentEvent`` 与会话服务包装为
TS 线上 HTTP/SSE 契约的服务进程层（Q7 线级兼容），不是 core 图执行层，
也不是 CLI 渲染层。依赖方向：cli → host → core → shared。
"""

__all__ = ["HostDeps", "create_app"]
