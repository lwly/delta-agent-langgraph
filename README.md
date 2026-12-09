# delta-agent-langgraph

LangGraph/LangChain 底座的 delta-agent 实现（M1/M2 MVP）。CLI 命令 `delta-lg`。

## 三版并存

本仓库与另外两个版本同机并存、各自演进，互不读写对方数据：

| 版本 | 模块前缀 | CLI | 配置目录 |
|------|----------|-----|----------|
| TS 版 | `delta_agent`（TS） | `delta` | `~/.delta/`、`<root>/.delta/` |
| 旧 Python 版（`delta-agent-python`） | `delta_agent_*` | `delta-py` | `~/.delta-py/`、`<root>/.delta-py/` |
| **本版（LangGraph）** | `delta_agent_langgraph_*` | `delta-lg` | `~/.delta-lg/`、`<root>/.delta-lg/` |

🔴 **隔离红线**：任何代码路径只读写 `~/.delta-lg/` 与 `<root>/.delta-lg/`，
禁止触碰 `.delta` / `.delta-py`（`ConfigDirs` 是路径解析唯一来源）。

## 人工迁移指引

- `models.json` / `mcp.json` 与旧版**同名同结构**，可直接复制：
  `cp ~/.delta-py/models.json ~/.delta-lg/models.json`
  `cp ~/.delta-py/mcp.json ~/.delta-lg/mcp.json`
- 会话历史（agent.db）结构不同（消息形态/迁移编号独立），不迁移；需要历史时在
  旧版导出文本后人工粘贴。
- 检查点库 `~/.delta-lg/checkpoints.db` 与业务库 `agent.db` 分文件（T08 已启用，
  WAL；跨进程断点续跑）。

## 快速开始

```bash
uv sync --frozen
# 零网络零密钥：Fake 三剧本
DELTA_FAKE_PROVIDER=scripted uv run delta-lg run "读取 note.txt" --json
DELTA_FAKE_PROVIDER=error    uv run delta-lg run "任务" --json   # 退出码 1
DELTA_FAKE_PROVIDER=burn     uv run delta-lg run "任务" --json   # 退出码 4（预算耗尽）
# 交互式
DELTA_FAKE_PROVIDER=scripted uv run delta-lg chat
# 会话列表 / 续跑
uv run delta-lg resume --list
uv run delta-lg resume <sessionId>
# Provider 配置管理（T06：anthropic / openai / deepseek / qwen）
uv run delta-lg models add deepseek --vendor deepseek --model deepseek-chat --key sk-xxx
uv run delta-lg models list
uv run delta-lg models test deepseek     # 1-token 连通探测
# Web host（M4/T10：默认 127.0.0.1:8108；Vue dist 可选托管）
DELTA_FAKE_PROVIDER=scripted uv run delta-lg serve --db ~/.delta-lg/agent.db
DELTA_FAKE_PROVIDER=scripted uv run delta-lg serve --web-dist ./web-dist --port 8108
# 会话回放（按任务边界只读渲染）
uv run delta-lg replay <sessionId> --db ~/.delta-lg/agent.db
```

## Provider 模型与 Key 存储（T06）

- 解析优先级：`DELTA_FAKE_PROVIDER` > `--provider` / `DELTA_PROVIDER` > 各家 Key
  环境变量（`ANTHROPIC_API_KEY` / `DEEPSEEK_API_KEY` / `DASHSCOPE_API_KEY` /
  `OPENAI_API_KEY`，按 anthropic→deepseek→qwen→openai 探测）> `models.json` 存储配置。
- Key 静态保护（K7 v1.1）：keyring 可用时明文入系统钥匙串（models.json 存
  `keyring:v1` 标记）；否则 AES-256-GCM 文件加密，master key 为 32 字节随机数存
  `~/.delta-lg/secret.key`（0600），密文 `enc:v1:<iv>:<tag>:<data>`。明文永不落
  models.json / 日志 / 异常。

### 四家真实连通手测记录（人工执行，不进 CI）

CI 只跑 respx 模拟探测；真实连通需人工持有各家 Key 后记录（日期 / Key 前 6 位 /
探测结果 / 延迟）：

| Provider | 日期 | 结果 | 备注 |
|----------|------|------|------|
| anthropic | （待手测） | — | `models test anthropic` |
| openai | （待手测） | — | `models test openai` |
| deepseek | （待手测） | — | `models test deepseek` |
| qwen | （待手测） | — | `models test qwen` |

## MCP 接入（T07）

- 配置：`~/.delta-lg/mcp.json` 与 `<项目>/.delta-lg/mcp.json`（项目级同名覆盖全局），
  `delta-lg mcp add/list/remove/test` 管理；http 传输的 header 值经 KeyStore
  加密落盘（`enc:v1:`），明文不落盘不落日志。
- 工具桥接：`langchain-mcp-adapters` + 改名桥接，契约名 `mcp__<server>__<tool>`；
  常驻会话（stdio 子进程每次运行只拉起一次，R13）；未登记 MCP 工具按 exec 档
  权限判定（§8 红线 7）。单服务器连接失败不阻塞会话启动（仅告警降级）。

## 架构（uv workspace 四包）

```
packages/shared   delta_agent_langgraph_shared  协议契约（11 类 AgentEvent，零框架依赖）
packages/core     delta_agent_langgraph_core    状态图 / 运行时 / 工具 / 会话库
packages/cli      delta_agent_langgraph_cli     delta-lg（chat / run / resume / models / mcp）
packages/host     delta_agent_langgraph_host    Web host（M4 占位）
```

依赖方向 `cli/host → core → shared`。运行参数经 `RunLimits` 闭包注入不入 state；
权限（D-2）、在途幂等键（D-1）、预算、待办、滚动摘要均随检查点恢复。

## 退出码（T09-2 全协议）

| 码 | 语义 |
|----|------|
| 0 | 成功 |
| 1 | 命令层编排异常（Provider 解析失败、会话不存在等，generic_error） |
| 2 | 引擎致命（error 事件非轮次上限，engine_fatal） |
| 3 | 轮次上限（error 文案含「已达最大轮次上限」，max_turns） |
| 4 | 预算耗尽（优先级高于 2/3，budget_exhausted） |
| 5 | SIGINT / KeyboardInterrupt（interrupted） |

## 执行模式（T09-3/T09-4）

`chat` / `run` / `resume` 均支持 `--mode react|plan-execute|multi-agent`
（kebab/snake 均可）：

- `react`（默认）：单线程七节点 ReAct 图，交互确认卡随检查点恢复；
- `plan-execute`：LLM 拆解计划 → tasks 落库 → 按拓扑层 `Send` 并行执行
  （层内并行、层间串行）→ 失败级联取消下游 → usage 聚合收口；
- `multi-agent`：编排器拆解 → Send 并行执行 → 检查者审阅闭环
  （verdict fail 且有返工计划时追加节点重跑，默认 1 轮）。

模式运行下：worker 级 `done`/`usage_summary` 事件被抑制，整个流以唯一
mode 级 `done` 结尾；worker 子图事件带 `agent` 标签（`plan-execute:1` /
`multi-agent:2`），主图事件 `agent` 恒为 null；headless 下 worker 高危确认
同样自动拒绝（fail-safe）。tasks 表为产品记录（不再承担 Worker Pool
claim/租约调度——并行调度由 LangGraph `Send` 承担，有意偏离旧版）。

## 已知语义边界

- headless JSON 报告 `result` 口径（已裁决差异，对齐旧版失效路径的注记）：
  旧版失败路径 `result = error.message + 后续文本`；新版 `result` 恒为
  text_delta 聚合文本，错误信息由 `errorCode` + 流中 `error` 事件承载，
  不再混入 `result`。

- 检查点落 `~/.delta-lg/checkpoints.db`（AsyncSqliteSaver，WAL，与 agent.db 分文件）：
  会话状态跨进程恢复；业务历史由 `agent.db` 承载（预算按 usage 表求和），
  工具结果由 `tool_results` 表持久化（D-1 跨进程回放依据）。
- llm 节点执行中被杀：LangGraph 恢复粒度是节点边界，llm 轮按新轮重跑
  （扣费窗口期边界，见 docs/spike-langgraph-api.md「D-1 幂等语义」附录）。
- headless 下高危确认**自动拒绝**（fail-safe）；`ask_user` 无提问通道时
  返回旧版同款 fail 错误（D-3），不产生 `confirm_request`。
- resume 无权限覆写入口（D-2）：权限/预算/摘要/待办随检查点恢复；
  模型/预算上限仍取 CLI 参数。
