# delta-agent LangGraph 版增量 PRD（简版）

> 版本：v0.1 ｜ 日期：2026-12-08 ｜ 状态：待评审
> 原始需求：「**再新建一个项目 用 LangGraph LangChain 再实现一波 先出个方案**」
> 行为参照：`~/work/project/delta-agent-python/`（自研引擎 Python 版，下称「旧版」；旧 PRD `docs/prd-python-rewrite.md`、设计 `docs/design-python-rewrite.md`、任务分解 `docs/tasks-qoder-handoff.md`、README）
> 本文只做产品需求分析，不含技术设计（技术设计由架构师负责）。

---

## 1. 项目信息

| 项 | 内容 |
|----|------|
| 项目名称 | `delta_agent_langgraph`（目录 `~/work/project/delta-agent-langgraph/`） |
| 语言 | 简体中文 |
| 技术栈方向 | Python ≥ 3.11 + LangGraph + LangChain（具体版本、是否采用 `langchain` 的 `create_agent` / 中间件体系、是否用 `langchain-mcp-adapters`，由架构师定） |
| CLI 命令名 | 推荐 `delta-lg`（**待确认**，见 Q2） |
| 关系定位 | **同一产品能力、不同引擎底座**：与 TS 版（`~/.delta/`）、旧版（`~/.delta-py/`）三版并存，互不读写；旧版只作行为口径参考，**不共享运行时代码** |
| 本轮范围 | 仅出方案（PRD + 架构设计 + 任务分解），不写代码，不改动旧项目 |

### 1.1 三版关系

```mermaid
flowchart LR
    U[CLI / Web 用户] --> T[TS 版 delta-agent<br/>~/.delta/]
    U --> P[旧版 delta-py<br/>自研 ReAct 引擎<br/>~/.delta-py/]
    U --> L[LangGraph 版 delta-lg<br/>图编排 + 检查点<br/>~/.delta-lg/]
    P -. 行为口径参考<br/>事件 / 命令 / 工具名 .-> L
    T -. 功能蓝本 .-> P
```

---

## 2. 产品目标

| # | 目标 | 衡量指标 |
|---|------|----------|
| G1 | **能力对齐旧版 M1–M2**：ReAct + 11 内置工具 + 权限三档 + 路径沙箱 + 多 Provider 流式 + MCP + 会话持久化/resume + CLI，用户感知与旧版一致 | 同一组 Fake Provider 剧本（scripted / error / burn）与事件流快照在两版上结果一致；CLI 参数、事件类型、工具名、错误码逐项对齐（见 §4 矩阵） |
| G2 | **用框架原生能力替换自研基建**：循环控制、工具调用分发、ToolCall 解析、流式归一、运行态持久化、中断恢复交给 LangGraph / LangChain，自研代码只保留「产品策略层」 | 自研代码集中在策略层（权限、沙箱、预算、压缩口径、提示词、UI）；获得旧版没有或成本很高的能力：断点恢复（含等待确认中的运行）、时间旅行调试、子图多 Agent |
| G3 | **行为兼容、配置独立**：AgentEvent 协议与 CLI 命令行保持与旧版一致；配置/数据落在新目录 | 全部读写限于 `~/.delta-lg/` 与 `.delta-lg/`，不触碰 `~/.delta/`、`~/.delta-py/`；`AgentEvent` 的 11 个事件类型与字段语义不变（新增事件须先回写文档） |

### 2.1 为什么要做这一版（对用户的价值）

| 用户痛点（旧版现状） | LangGraph 版带来的变化 | 框架能力依据 |
|----------------------|------------------------|--------------|
| 会话中断只能「恢复历史消息再继续」，运行到一半（如正在等工具确认）被 Ctrl-C / 进程退出，本次运行进度丢失 | **断点恢复**：每一步落检查点，`resume` 可从任意步骤继续，包括正在等待确认的那一步 | 检查点持久化（checkpointer，`SqliteSaver` 本地文件可用）；`interrupt` 后线程标记为 interrupted，可隔任意时间恢复 |
| 确认流是自研的「挂起 future + 回传」协议，CLI 与 Web 各接一套 | **人工介入（HITL）统一走 interrupt**：CLI 确认卡、Web `POST /confirm`、headless 自动拒绝是同一机制的三个前端 | `interrupt()` + `Command(resume=...)`；LangChain 提供 `HumanInTheLoopMiddleware`（按工具、按参数条件触发审批） |
| 出错后只能从头重跑，无法「回到第 3 步换条路」 | **时间旅行**：浏览历史检查点、修改状态、从分叉点重跑（调试 / 复盘 / A-B 对比） | `get_state_history` + `update_state` + 指定 `checkpoint_id` 重放 |
| Plan-Execute / Multi-Agent 是手写编排，各有独立状态与事件 | **子图多 Agent**：每个 Agent 是子图，共享检查点命名空间，可独立中断/恢复/流式 | 子图 + `Send` / `Command` 原语；流式支持 `subgraphs` |
| 流式输出自写 SSE 解析与 ToolCall 分片累积（旧版 `sse.py` + `toolcall_accum.py` 约 300 行） | 由 LangChain ChatModel 承担，`stream_mode` 一次取 token / 节点更新 / 自定义事件 | `messages` / `updates` / `values` / `custom` / `tools` / `checkpoints` 等流模式 |

> 以上为产品层描述，具体 API 版本与用法以架构师核实为准（框架迭代快，LangGraph 1.2+ 引入事件流 API、LangChain 1.x 引入中间件体系）。

---

## 3. 用户故事（仅列与 LangGraph 版相关的变更 / 新增）

| 编号 | 角色 | 故事 | 验收标准 |
|------|------|------|----------|
| US-L01 | 旧版 CLI 用户 | 我把 `delta-py` 换成 `delta-lg`，命令、参数、输出渲染不变，无需重新学习 | `chat / run / resume / replay / models / mcp / serve` 子命令与选项对齐旧版；`AgentEvent` 11 类事件同名同义；工具名相同 |
| US-L02 | CLI 用户 | 运行中途 Ctrl-C 或进程被杀后，我用 `resume` 能**从断点继续本次任务**（含正在等待确认的工具调用），而不是只恢复聊天历史 | 运行态（检查点）落盘；`resume <id>` 后先重现未决的 `confirm_request`，用户答复后继续执行 |
| US-L03 | 谨慎的用户 | 高危工具确认在 CLI / Web / 脚本三条路径上行为一致 | CLI 确认卡与 Web `POST /api/sessions/{id}/confirm` 走同一 interrupt；headless `--json` 无确认通道，confirm 档工具自动拒绝（fail-safe，对齐旧版） |
| US-L04 | 二次开发者 | 我把 LangGraph 版当库用：一个 session 对应一个 thread，可用框架标准接口查看状态 | `thread_id == sessionId`；`graph.get_state(config)` 可读当前消息与下一步节点；事件流可编程消费 |
| US-L05 | 调试 / 复盘用户 | 任务走错后，我回到某个历史检查点、改状态、换条路重跑，原路径不受影响 | 提供 `replay --checkpoints` 列表 + `resume --at <checkpoint>` 分叉重跑（P2）；分叉生成新会话，不覆盖原会话 |
| US-L06 | 复杂任务用户 | Plan-Execute 与 Multi-Agent 用子图实现，每个子 Agent 的进度可单独观察与中断 | `--mode plan-execute / multi-agent` 行为对齐旧版；子 Agent 事件带 agent 标识透传到 CLI |
| US-L07 | E2E / 测试人员 | 我沿用旧版的零网络零密钥测试法 | `DELTA_FAKE_PROVIDER=scripted\|error\|burn` 语义对齐旧版，Fake Provider 以 LangChain 自定义 ChatModel 形态接入（**待确认**变量名，见 Q6） |

---

## 4. 功能对齐矩阵

处置口径：**保留**（语义不变，可能换实现）｜**由框架替代**（自研实现删掉，语义靠框架能力 + 薄适配层保证）｜**延后**（MVP 后阶段做）｜**不做**（本版明确不实现）。

| # | 旧版模块 | 旧版落点（参考） | 处置 | 阶段 | 一句理由 |
|---|----------|------------------|------|------|----------|
| F1 | ReAct 主循环（轮次上限、自愈重试、流式回传） | `engine/react.py` | **由框架替代** | M1 | 循环 = 图节点 model → tools → model；轮次上限 / 自愈重试以节点或中间件保留语义 |
| F2 | Token 预算（会话级 200k / $5，预警与耗尽终止） | `context/budget.py` | **保留** | M1 | 产品策略，与引擎无关；预算状态需进图状态以便随检查点恢复 |
| F3 | 上下文压缩（80% 触发 / 55% 目标 / 保留最近 6 轮 + 滚动摘要） | `context/compressor.py` | **保留口径，实现待定** | M1 | 触发阈值与保留规则不变；自研节点或框架内置摘要中间件由架构师选（见 Q5） |
| F4 | 7 层系统提示词组装 + 三级覆盖 | `prompts/*` | **保留** | M1 / 覆盖机制 M2 | 纯产品内容；MVP 先做 Identity / 环境 / 工具 / 模式层，项目级 `agent.md` 覆盖随 M2 |
| F5 | 内置 11 工具 + 注册表 + 并行执行（write 按文件互斥、`run_command` 并发上限） | `tools/*` | **保留**（包装为 LangChain Tool） | M1；并行策略 M2 | 工具是产品资产，与引擎无关；并行分发可交给框架 ToolNode，互斥 / 并发上限策略需架构师验证可落地 |
| F6 | 权限三档 plan / default / yolo（yolo 双重开启、工具级 allowlist、确认挂起-恢复） | `tools/permissions.py` | **语义保留，机制由框架替代** | M1 | 三档判定规则不变；「确认」改用 `interrupt` 实现，CLI / Web / headless 共用一套 |
| F7 | 路径沙箱 + 命令白名单（含复合命令防御 N10） | `tools/sandbox.py` | **保留** | M1 | 安全防线必须自研可控，与框架无关 |
| F8 | 多 Provider 流式（Anthropic / OpenAI 兼容 / DeepSeek / Qwen preset） | `llm/providers/*`、`llm/sse.py` | **由框架替代** | M1 单家；M2 四家 | 改用 LangChain ChatModel；preset（默认 base_url / 模型名）作为配置保留 |
| F9 | ToolCall 分片累积解析 | `llm/toolcall_accum.py` | **由框架替代 → 不再自研** | — | LangChain 已处理流式工具调用分片，旧版 163 行自研代码直接消失 |
| F10 | Fake Provider（scripted / error / burn） | `llm/fake.py` | **保留** | M1 | 零网络零密钥 E2E 的核心手段；以自定义 ChatModel 接入 |
| F11 | 大模型配置 `models.json` + Key 加密（keyring 优先，AES-256-GCM 兜底） | `providers/*` | **保留** | M2 | 与 Provider 实现无关；加密方案沿用旧版 K7 口径，密钥文件落新目录 |
| F12 | MCP（stdio + streamable HTTP，`mcp add/list/remove`，工具名 `mcp__<server>__<tool>`） | `mcp/*`、`cli/commands/mcp.py` | **CLI 与配置保留，接入层由框架替代** | M2 | 优先用 `langchain-mcp-adapters` 或 MCP 官方 SDK；工具命名规则必须保持（提示词与权限映射依赖它） |
| F13 | 会话库（projects / sessions / messages / usage / compactions，WAL，migration） | `session/store.py`、`migrations.py` | **保留** | M1 | 业务数据与检索口径不变；运行态（检查点）另存，见 F14 |
| F14 | 运行态持久化与 resume（旧版仅恢复历史消息） | `session/service.py`、`cli/commands/resume.py` | **由框架替代（增强）** | M1 内存检查点；M2 `SqliteSaver` | 检查点 = 运行态；`thread_id = sessionId`；M2 起支持断点续跑 |
| F15 | CLI：`chat / run / resume / models / mcp / replay / serve`、确认卡、流式渲染 | `cli/*` | **保留** | M1 起 | 命令名与参数对齐旧版，仅可执行文件名改为 `delta-lg` |
| F16 | headless JSON 报告 + 退出码 0–5 | `cli/headless.py` | **保留** | 基础 `--json` 在 M1；完整退出码 M3 | 脚本集成契约；退出码判定口径（轮次上限 / 预算耗尽 / 引擎致命）沿用旧版 |
| F17 | Plan-Execute（规划 DAG / 分层并行） | `engine/plan_execute.py`、`planning.py` | **延后** | M3 | 以子图实现；MVP 不交付 |
| F18 | Multi-Agent（编排者 / 规划者 / Worker Pool / 检查者） | `engine/multi_agent.py` | **延后** | M3 | 以子图 + `Send` 实现，Worker Pool 竞争领取语义需架构师验证 |
| F19 | Web host（127.0.0.1 HTTP + SSE、静态页、confirm 回传） | `host/*`、`server/*` | **延后** | M4 | HTTP API 形态保留；confirm 改为 interrupt 恢复 |
| F20 | 记忆 L1 / L2 / L3 + `save_memory` / `recall_memory` | `memory/*` | **延后** | M4 | 语义保留；框架 Store 能否承接 L2 由架构师评估 |
| F21 | Skills（三层覆盖、两阶段加载） | `skills/*` | **延后** | M4 | 与引擎无关，可平移口径 |
| F22 | 会话检索（FTS5 + LIKE 兜底） | `session/search.py` | **延后** | M4 | 与引擎无关 |
| F23 | 回放（按 user 消息切分任务时间线） | `cli/commands/replay.py` | **延后**；新增检查点时间旅行 | M4 / P2 | 时间线回放口径不变；检查点分叉重跑是本版新增 |
| F24 | 三引擎可插拔（`engine/hub.py`） | `engine/base.py` | **不做** | — | 本版只以 LangGraph 为底座，不再抽象「引擎接口」 |
| F25 | 与旧版 / TS 版共享代码或配置互通 | — | **不做** | — | 已拍板：全新独立项目，配置目录隔离 |

---

## 5. 需求池

### P0 —— MVP（对齐旧版 M1–M2）

| 编号 | 需求 | 验收要点 |
|------|------|----------|
| P0-01 | 图编排 ReAct：模型节点 → 工具节点循环，直到无 tool_calls | 事件序对齐旧版：`tool_call_start` ×N → `tool_result` ×N；`max_turns` 可配，达上限发 `error` + `done` |
| P0-02 | 流式事件桥接：框架流 → 旧版 `AgentEvent`（11 类） | `text_delta` / `thinking_delta` 逐 token；字段 camelCase；禁止私加事件类型 |
| P0-03 | 内置 11 工具（`read_file` `write_file` `edit_file` `list_dir` `glob_search` `grep_search` `run_command` `run_tests` `web_fetch` `todo_write` `ask_user`） | 工具名、参数 schema、输出格式与旧版一致；`todo_write` 状态进图状态 |
| P0-04 | 权限三档 + 确认（interrupt 实现） | plan 只读 / default 写需确认 / yolo 双重开启；白名单外 `run_command` 仍需确认；`ask_user` 同走 interrupt |
| P0-05 | 路径沙箱 + 命令白名单 | `../`、绝对路径、软链接逃逸全拒绝；复合命令（`;` `&&` `\|` `$(`）不放行 |
| P0-06 | 会话级预算 + 上下文压缩 | 默认 200k tokens / 5.0 USD；80% 预警、耗尽优雅终止；压缩阈值与保留规则对齐旧版 |
| P0-07 | 系统提示词组装（MVP 层级） | Identity / 环境（cwd、平台、日期）/ 工具清单 / 模式提示词 |
| P0-08 | 多 Provider（M2）：Anthropic / OpenAI 兼容 / DeepSeek / Qwen preset | 四家均流式可用；`--provider` / `--model` / 环境变量解析链对齐旧版 |
| P0-09 | `models.json` 管理 + Key 加密（M2） | `models list/add/remove/default/test`；keyring 优先、AES-256-GCM 兜底；`~/.delta-lg/secret.key` 0600 |
| P0-10 | 会话库 + CLI `chat` / `resume`（含 `--list`） | 消息、用量、压缩记录落库；`resume` 恢复历史并续聊 |
| P0-11 | 检查点持久化 + 断点续跑（M2） | 中断后 `resume` 从断点继续，未决 `confirm_request` 重现；thread_id = sessionId |
| P0-12 | MCP（M2）：stdio + streamable HTTP，`mcp add/list/remove` | 工具名 `mcp__<server>__<tool>`；未登记工具按 exec 档处理；`.delta-lg/mcp.json` 格式对齐旧版 |
| P0-13 | 多工具并行（M2） | 单轮多 tool_call 并行；write 类按文件互斥；`run_command` 并发上限 |
| P0-14 | CLI 对齐：`chat`（REPL + 确认卡 + 流式渲染）、`run`、`resume` | 参数与旧版逐一对应（`--json --provider --model --permission --yolo --max-cost --max-turns --mode`） |
| P0-15 | Fake Provider + 隔离 HOME 的 E2E | `scripted / error / burn` 三类剧本可跑通；CI 零网络零密钥 |
| P0-16 | 配置目录隔离 | 仅读写 `~/.delta-lg/` 与 `.delta-lg/`；测试断言不触碰 `~/.delta/`、`~/.delta-py/` |

### P1 —— 后续阶段

| 编号 | 需求 | 说明 |
|------|------|------|
| P1-01 | headless 完整协议 | `--json` 报告字段与退出码 0–5 全语义；无确认通道自动拒绝 |
| P1-02 | Plan-Execute 子图 | 行为对齐旧版；子图事件透传 |
| P1-03 | Multi-Agent 子图 | 编排 / 规划 / Worker Pool / 检查者闭环 |
| P1-04 | Web host | 127.0.0.1 HTTP + SSE；`POST /confirm` 走 interrupt 恢复；前端策略待确认（Q7） |
| P1-05 | 记忆 L1–L3 + `save_memory` / `recall_memory` | 语义对齐旧版 |
| P1-06 | Skills 两阶段加载 + `load_skill` / `unload_skill` | 语义对齐旧版 |
| P1-07 | 会话检索 | FTS5 + LIKE 兜底；`/api/search` |
| P1-08 | `replay` 时间线回放 | 按 user 消息切分任务段 |
| P1-09 | 三级覆盖（内置 < 项目级 `.delta-lg/` < 会话级） | Identity 层不可覆盖 |
| P1-10 | `--mode` 三模式统一入口 | `react / plan-execute / multi-agent` |

### P2 —— 远期

| 编号 | 需求 | 说明 |
|------|------|------|
| P2-01 | 时间旅行调试：`replay --checkpoints`、`resume --at <checkpoint>` 分叉重跑 | 本版独有能力；分叉生成新会话 |
| P2-02 | LangGraph Studio / 标准调试接口接入 | 本地开发调试用 |
| P2-03 | 检查点保留策略与清理命令 | 长会话检查点无界增长需治理 |
| P2-04 | 容器级沙箱（Seatbelt / Docker） | 对齐旧版 P1-07 |
| P2-05 | 其余旧版 P1/P2 功能（cron、Hook、子代理即工具、文件变更管理等） | 按需另立 PRD |

---

## 6. 分期建议

| 阶段 | 范围 | 对齐旧版 | 退出标准 |
|------|------|----------|----------|
| **M1-LG** | 图编排 ReAct + 11 工具 + 权限三档（interrupt 确认）+ 沙箱 + 预算/压缩 + 提示词 MVP 层 + 单 Provider（Anthropic）+ Fake Provider + 会话库 + `chat / resume` + 内存检查点 | M1-Py | scripted / error / burn 三剧本 E2E 通过；事件流快照与旧版一致；确认卡可用 |
| **M2-LG** | 四家 Provider + `models` 命令与 Key 加密 + MCP + 并行工具 + `SqliteSaver` 断点续跑 + 项目级配置 | M2-Py | 四家连通；MCP 工具可见可调；杀进程后 `resume` 从断点续跑 |
| **M3-LG** | headless 完整协议 + `run --json` + Plan-Execute 子图 + Multi-Agent 子图 | M3-Py（子集） | `--mode` 三模式可用；退出码 0–5 全覆盖 |
| **M4-LG** | Web host + 记忆 + Skills + 检索 + `replay` | M4-Py（核心六项） | Web 端可发消息、看流、确认 |
| **M5-LG** | 时间旅行调试命令、检查点清理、Studio 接入 | （旧版无） | 本版差异化能力可用 |

**MVP = M1-LG + M2-LG。** M1 用内存检查点先把链路跑通，M2 换持久化检查点获得断点续跑——避免第一里程碑就背上调试 SQLite 检查点存储的负担。

```mermaid
flowchart LR
    M1[M1-LG<br/>ReAct on Graph<br/>工具/权限/沙箱<br/>单 Provider] --> M2[M2-LG<br/>四家 Provider<br/>MCP / 并行<br/>断点续跑]
    M2 --> M3[M3-LG<br/>headless 协议<br/>Plan-Execute / Multi-Agent 子图]
    M3 --> M4[M4-LG<br/>Web host<br/>记忆 / Skills / 检索 / replay]
    M4 --> M5[M5-LG<br/>时间旅行调试<br/>检查点治理]
```

---

## 7. 非目标（本版明确不做）

| # | 不做的事 | 说明 |
|---|----------|------|
| N1 | 不共享旧版 / TS 版任何运行时代码或包 | 仅行为口径参考；不抽公共库 |
| N2 | 不读写 `~/.delta/`、`~/.delta-py/` 及其项目级目录 | 配置、数据库、密钥全部隔离；不提供自动迁移 |
| N3 | 不保留「多引擎可插拔」抽象 | 只有 LangGraph 一种底座 |
| N4 | 不自研 SSE 解析、ToolCall 分片累积 | 交给 LangChain ChatModel |
| N5 | 不改动 `AgentEvent` 事件类型集合与语义 | 新增事件先回写文档 |
| N6 | 不在 MVP 交付 Plan-Execute / Multi-Agent / Web host / 记忆 / Skills / 检索 / replay | 放 M3–M4 |
| N7 | 不做云端 / Postgres 检查点存储、不做 LangGraph Platform 部署 | 仅本地单机 |
| N8 | 不做旧版 P1 批次功能（cron、Hook、Worktree、后台任务等） | 按需另立 PRD |
| N9 | 本轮不写代码 | 仅方案 |

---

## 8. UI / 交互说明

### 8.1 原则

CLI 命令、参数、交互形态**与旧版保持一致**，仅可执行文件名不同，便于复用 UI 层代码与用户心智。前端渲染层（流式光标、diff、确认卡）属 UI 资产，可参照旧版实现思路重写（不复制代码）。

### 8.2 命令表（MVP）

| 命令 | 说明 | 与旧版差异 |
|------|------|----------|
| `delta-lg` / `delta-lg chat [任务]` | 无参数进入交互 REPL；带参数一次性执行 | 无 |
| `delta-lg chat --json` | headless：stdout 输出 JSON 报告 | 无（完整退出码 M3） |
| `delta-lg chat --permission <plan\|default\|yolo> --yolo` | 权限三档；yolo 需双重开启 | 无 |
| `delta-lg chat --max-cost <usd> --max-turns <n>` | 会话预算与轮次上限 | 无 |
| `delta-lg chat --mode react` | 执行模式（MVP 仅 react） | 其余模式 M3 |
| `delta-lg run "任务" --json` | 一次性任务 | 无 |
| `delta-lg resume [会话ID]` / `resume --list` | 恢复会话 | **增强**：M2 起从断点续跑 |
| `delta-lg models list/add/remove/default/test` | Provider 配置 | 无 |
| `delta-lg mcp add/list/remove` | MCP 配置（`--transport stdio\|http`） | 无 |
| `delta-lg replay [会话ID]` | 时间线回放 | M4；检查点视图 P2 |
| `delta-lg serve --port 8108` | Web host | M4；端口默认改 8108 避免与旧版 8107 冲突 |

### 8.3 确认流（interrupt）

```mermaid
sequenceDiagram
    participant U as 用户
    participant C as CLI / Web
    participant G as LangGraph 图
    G->>G: 工具节点判定需确认 → interrupt(ConfirmRequest)
    G-->>C: __interrupt__（检查点已落盘，运行态安全）
    C-->>U: 确认卡（允许 / 拒绝 / 编辑参数）
    U-->>C: 选择
    C->>G: Command(resume=ConfirmResult)
    G->>G: 从该节点恢复执行
```

- CLI：Rich 确认卡；Web：`POST /api/sessions/{id}/confirm`；headless：自动拒绝。
- 产品层注意：`interrupt` 恢复时**该节点内 interrupt 之前的工作会重跑**，因此工具节点的副作用必须位于 interrupt 之后（架构师需在设计中保证，见风险 R2）。

### 8.4 配置目录隔离

| 位置 | 旧版 | LangGraph 版（推荐） |
|------|------|----------------------|
| 用户级配置 | `~/.delta-py/` | `~/.delta-lg/` |
| 项目级配置 | `.delta-py/` | `.delta-lg/` |
| 会话库 | `~/.delta-py/agent.db` | `~/.delta-lg/agent.db` |
| 检查点库 | （无） | `~/.delta-lg/checkpoints.db`（与业务库分文件，**待确认**，见 Q4） |
| 密钥 | `~/.delta-py/secret.key` | `~/.delta-lg/secret.key` |
| Provider / MCP 配置 | `models.json` / `mcp.json` | 同名同结构，便于人工对照迁移（不做自动迁移） |

---

## 9. 决策记录（2026-12-08 用户拍板）

> 状态：Q1 / Q3 / Q4 / Q5 已由用户明确拍板（见「用户决策」列）；Q2 / Q6 / Q7 / Q8 / Q9 / Q10 未单独提问，沿用推荐默认值执行。架构侧额外拍板项见 §9.1。

| # | 问题 | 推荐默认值 | 备选项 | 用户决策（2026-12-08） |
|---|------|-----------|--------|----------------------|
| Q1 | MVP 范围 | **M1-LG + M2-LG**：ReAct + 工具 + 权限 + 沙箱 + 多 Provider + MCP + 会话持久化/断点续跑 + CLI；Plan-Execute / Multi-Agent / Web / 记忆 / Skills / replay 后置 | a) MVP 只做 M1-LG（更小步快跑）；b) MVP 必须含 Plan-Execute（旧 PRD Q7 曾有此分歧） | **✅ 采纳推荐：M1-LG + M2-LG**（保留断点续跑、四家 Provider、MCP、多工具并行） |
| Q2 | CLI 可执行文件名 / 包名 | **`delta-lg`**，包 `delta_agent_langgraph` | a) `delta-graph`；b) `delta-py-lg`；c) 沿用 `delta`（与 TS 版冲突，不建议） | 未提问，沿用推荐 |
| Q3 | 事件协议与命令行是否与旧版一致 | **一致**（AgentEvent 11 类不变；命令参数对齐） | a) 借机重构事件模型（会断 UI 复用，不建议） | **✅ 采纳推荐：严格一致**——11 类 `AgentEvent` 类型名/字段/语义逐项对齐旧版，禁止私加事件类型 |
| Q4 | 检查点存储 | **本地 SQLite（`SqliteSaver`），与业务库分文件** | a) 与业务库同文件；b) MVP 用内存检查点、持久化后置（断点续跑随之延后） | **✅ 采纳推荐：`AsyncSqliteSaver` 分文件**（`~/.delta-lg/checkpoints.db`，与 `agent.db` 分离），M1 内存检查点仅作链路打通 |
| Q5 | 上下文压缩实现 | **沿用旧版口径自研节点**（80%/55%/6 轮，摘要提示词可控） | a) 用 LangChain 内置摘要中间件（省工但阈值与保留规则可能偏离旧版） | **⚠️ 用户曾选择备选项 a，但 T01 spike (j) 实证不达标，按 §10 R14 门禁回退自研 `compact` 节点**（2026-12-08）。内置摘要无「6 轮」口径、`fraction` 基准错误、不发射 `compact_start/done`、摘要替换消息历史而非写 `summary+summary_upto`，无法对齐事件快照与 D4。证据见 `docs/spike-langgraph-api.md` L417–421 / L475–479 |
| Q6 | Fake Provider 环境变量名 | **沿用 `DELTA_FAKE_PROVIDER`**（取值 scripted/error/burn，与旧版测试语义一致，便于对照） | a) `DELTA_LG_FAKE_PROVIDER`（彻底隔离，避免三版同机时误触） | 未提问，沿用推荐 |
| Q7 | Web host 前端策略（M4，可后拍板） | **复用旧版静态页思路，后端重写** | a) 复用 TS 版 Vue 构建产物；b) 前后端都重写 | **✅ 用户拍板（2026-12-09）：复用 TS 版 Vue 构建产物**——Python 后端重写，接口层与 TS 版 HTTP/SSE 契约线级兼容，Vue 构建产物原样对接 |
| Q8 | MCP 接入方式 | **`langchain-mcp-adapters`**；工具命名 `mcp__<server>__<tool>` 保持 | a) 直接用 MCP 官方 SDK 自写桥接（可控长连接 / 超时 / 请求头加密，但要自研）；注意 adapters 默认每次调用新建会话（无状态），与旧版常驻连接行为不同 | 未提问，沿用推荐 |
| Q9 | Python 最低版本 | **≥ 3.11**（与旧版一致，满足框架要求） | a) ≥ 3.12 | 未提问，沿用推荐（框架硬性要求） |
| Q10 | 三版长期关系 | **三版并存、各自演进**；LangGraph 版若验证成功可作为后续主底座 | a) LangGraph 版验证后替代旧版 delta-py；b) 仅作技术验证不承诺长期维护 | 未提问，沿用推荐 |

### 9.1 架构侧额外拍板（2026-12-08）

| # | 事项 | 用户决策 | 对范围/设计的影响 |
|---|------|----------|-------------------|
| D-1 | **N7 重复扣费 / 工具重跑**（设计 §9.2 N7）：进程在 `llm` / `tools` 节点中途被杀，恢复会重调模型或重跑工具，原 PRD R2 要求「不得出现重复写文件 / 重复扣费」 | **✅ 引入在途调用标记 / 幂等键**，严格满足 R2，不放宽口径 | 设计须新增在途调用状态（入检查点），`llm` / `tools` 节点消费前先做幂等判定；T08 断点续跑验收须增加「重复扣费零次、重复副作用零次」断言 |
| D-2 | **权限状态是否随检查点恢复**（设计 §2.2 把 `PermissionPolicy` 放入 `RunLimits` 不入 state）：PRD 硬契约要求进图状态 | **✅ 进图状态随检查点恢复**，对齐 PRD 硬契约，不采用「resume 参数为准」 | 设计 §2.2 `AgentState` 新增权限字段，§9.2 N6 改为「权限状态以检查点为准」；预算/todo/压缩/权限四类状态统一随检查点恢复 |
| D-3 | **N11 headless 下 `ask_user`**（设计把 `ask_user` 复用 `confirm_request` 并自动回答）：偏离旧版 headless 报错口径 | **✅ 恢复旧版口径**——headless 下 `ask_user` 保持报错 `fail`，仅高危确认走自动拒绝 | 设计 §9.2 N11 改为旧版口径；`ask_user` 不再复用 `confirm_request`，避免 G3「11 类事件语义不变」漂移；§2.6 事件映射与 T04 验收相应调整 |

---

## 10. 开放风险（供架构师评估）

> 更新：R2 已由 D-1 拍板（引入幂等键/在途标记），不再是开放风险；其余风险维持。

| 风险 | 说明 | 状态 |
|------|------|------|
| R1 框架版本迭代快 | LangGraph / LangChain 近一年 API 变动频繁（1.x 中间件体系、1.2 事件流 API）；需锁定版本并在设计中标注所依据的 API 版本 | 开放 |
| R2 interrupt 重跑语义 | 恢复时节点内 interrupt 之前的工作会重执行；工具副作用、LLM 调用位置需在图设计中规避重复执行（产品要求：不得出现重复写文件 / 重复扣费） | **已决策（D-1：幂等键/在途标记严格满足）** |
| R3 事件映射完整性 | 框架 `stream_mode` 与旧版 `AgentEvent` 非一一对应（如 `tool_call_start` 时机、`budget_warning`、`compact_*` 需用 custom 流补齐）；映射表需架构师产出并评审 | 开放（Q3 已决策严格一致，增加映射对齐要求） |
| R4 并行工具策略落地 | write 按文件互斥、`run_command` 并发上限依赖框架 ToolNode 的并行机制是否可注入；若不可行需自写工具节点 | 开放 |
| R5 三版并存混淆 | 用户机器上可能同时存在 `~/.delta/`、`~/.delta-py/`、`~/.delta-lg/`；首次使用需重新配置 Provider / MCP；建议提供人工迁移指引（不做自动迁移） | 开放 |
| R6 行为对齐成本 | 以 §4 矩阵「保留 / 语义保留」项为验收边界，不承诺旧版 P1 批次功能对齐 | 开放 |
| R7（新增）Q5 压缩实现偏离 | 用户选择 LangChain 内置摘要，阈值与保留规则可能偏离旧版 80%/55%/6 轮口径，影响快照对齐 | **开放（需在设计中补齐阈值映射）** |
