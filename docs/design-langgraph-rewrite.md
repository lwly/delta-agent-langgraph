# delta-agent LangGraph 版系统设计与任务分解

> 版本：v1.0 ｜ 日期：2026-12-08 ｜ 作者：架构师
> 上游输入：`docs/prd-langgraph-rewrite.md`（v0.1）｜ 行为口径参照：`~/work/project/delta-agent-python/docs/design-python-rewrite.md`（v1.1）及其源码
> 状态：已评审并回写用户决策（2026-12-08）｜ 本文档仅做设计与任务分解，不含代码实现，不改动旧项目
>
> **决策回写说明（2026-12-08）**：用户已拍板 Q1/Q3/Q4/Q5 及三项架构侧事项（幂等键、权限入 state、ask_user 恢复旧版口径）。其中 Q5 用户选择「LangChain 内置摘要」（非架构推荐的自研节点），D4 / K5 / §2.9 工作集投影口径须据此调整，阈值与保留规则可能偏离旧版——标记为待落实项。原「待拍板」条目已在 §1.3 / §2.2 / §9 / §10 标记为已决策。
>
> **框架 API 核实说明**：本文所引 LangGraph / LangChain API 均于 2026-12-08 通过官方文档与 PyPI 核实，版本基线见 §1.2。凡文档未明示、需代码实证的点，均标注「**需在 M1 首个任务中实证**」，不把推测写成事实。

---

## Part A：系统设计

## 1. 实现方案 + 框架选型

### 1.1 核心技术难点分析

| # | 难点 | 说明 | 应对策略 |
|---|------|------|----------|
| D1 | 框架流 ≠ 旧版事件协议 | LangGraph 的 `stream_mode`（`messages` / `custom` / `updates`…）与旧版 11 类 `AgentEvent` 非一一对应；`tool_call_start` 时机、`budget_warning`、`compact_*`、`usage_summary`、`done` 在框架侧没有现成事件 | **事件桥接层 `EventBridge`**：节点内用 `get_stream_writer()` 发 custom 事件补齐策略类事件；token 走 `messages` 模式；确认走 interrupt。映射表见 §2.6，顺序契约见 §8 |
| D2 | interrupt 恢复时节点**从头重跑** | 官方明确：resume 时节点从第一行重新执行，`interrupt()` 之前的工作会重复（PRD R2） | 图结构保证：**只有 `confirm` 节点调用 `interrupt()`，且 interrupt 之前零副作用、零事件**（interrupt 载荷所需的纯读 state 计算允许在调用前进行，resume 重跑幂等）；其余节点无 interrupt；custom 事件只在无 interrupt 的节点发射（§2.4） |
| D3 | 并行工具 + 互斥 + 并发上限 | 框架 `ToolNode` 用 `asyncio.gather` 并行，无并发上限注入口、无按文件互斥钩子；默认错误处理只捕获 `ToolInvocationError`（已核实源码）；并行工具中首个 `GraphInterrupt` 会取消兄弟协程 | **自研薄 tools 节点**（§2.7）：`asyncio.TaskGroup` + 按解析后绝对路径的 `asyncio.Lock` + `asyncio.Semaphore(2)`；interrupt 不放在并行节点内 |
| D4 | 上下文压缩 vs `add_messages` 只追加 | LangGraph `messages` 通道由 `add_messages` 归约，节点无法"删除"旧消息；旧版压缩是替换引擎工作集（存储永不删除） | **工作集投影**：`messages` 永不删；`compact` 节点只写 `summary` + `summary_upto`；`llm` 节点每轮投影工作集 = System + 摘要 + `messages[summary_upto:]`（§2.3，**实现有意偏离、语义不变**） |
| D5 | 业务库 vs 检查点双真相 | 会话库（messages/usage/compactions）是产品记录；检查点是运行态；进程被杀后两者可能不一致 | 业务库为**产品真相**，检查点为**运行态镜像**：线程无检查点时从业务库 hydrate；预算从 usage 表重建；事件实时落库（§2.8） |
| D6 | 确认流三端统一 | CLI 确认卡 / Web `POST /confirm` / headless 自动拒绝必须是同一机制 | 全部走 `confirm` 节点的 `interrupt()` + `Command(resume=[...])`；headless 无确认通道 → 桥接层见到 interrupt 直接 `resume` 拒绝（fail-safe） |
| D7 | 零网络零密钥 E2E | 旧版 `DELTA_FAKE_PROVIDER=scripted\|error\|burn` 三剧本是验收核心 | `FakeChatModel(BaseChatModel)`：实现 `_agenerate` / `_astream` / `bind_tools`，按剧本产出 `AIMessageChunk`（含 `tool_call_chunks` 分片与 `usage_metadata`）；剧本语义与旧版逐项对齐 |
| D8 | 框架版本迭代快 | 1.x 中间件体系、1.1 v2 流格式、1.2 事件流 API（v3）变动频繁（PRD R1） | 锁 minor 版本 + `uv.lock`；桥接层 `EventBridge` 隔离所有框架流 API；`create_agent` / 中间件体系**不采用**，只用 LangGraph 低阶原语（§1.3 K3） |

### 1.2 版本基线（PyPI 核实于 2026-12-08）

| 包 | 最新稳定版 | 本设计约束 | 用途 |
|----|-----------|-----------|------|
| `langgraph` | 1.2.25（2026-12-01） | `>=1.2.12,<1.3` | `StateGraph`、`interrupt`/`Command`、`astream`、`get_stream_writer`、`InMemorySaver`（经 `langgraph-checkpoint`） |
| `langgraph-checkpoint-sqlite` | 3.1.3（2026-10-31） | `>=3.1,<3.2` | `AsyncSqliteSaver`（M2） |
| `langchain-core` | 1.9.2（2026-12-07） | `>=1.9,<1.10` | `BaseChatModel`、`AIMessageChunk`、`StructuredTool`、消息类型 |
| `langchain` | 1.5.2（2026-11-18） | `>=1.5.2,<1.6` | `init_chat_model`（可选）；**不用** `create_agent` / 中间件 |
| `langchain-anthropic` | 1.9.0（2026-12-05） | `>=1.9,<1.10` | `ChatAnthropic` |
| `langchain-openai` | 1.8.8（2026-12-07） | `>=1.8,<1.9` | `ChatOpenAI(base_url=...)`：OpenAI / DeepSeek / Qwen 三家 preset 共用 |
| `langchain-mcp-adapters` | 0.3.2（2026-08-06） | `>=0.3.2,<0.4` | `MultiServerMCPClient` / `load_mcp_tools`（M2） |

> Python 下限：`langchain` / `langchain-core` / `langchain-anthropic` 均 **requires-python ≥ 3.11**，`langgraph` ≥ 3.10。PRD Q9 的「≥ 3.11」由框架硬性要求坐实，无余地。

### 1.3 关键决策（K 系列）

> 状态：K1–K10 原为「推荐、待用户确认」。2026-12-08 用户拍板后，K5 按用户选择改为 **LangChain 内置摘要**（非原推荐），K7 确认采用 SqliteSaver 分文件；其余 K 项未单独提问，按推荐执行。详见 §9。

| # | 决策点 | **结论（✅ 已确认 / ⚠️ 用户改选）** | 理由 |
|---|--------|---------|------|
| K1 | 低阶图编排 vs `create_agent` + 中间件 | **低阶 `StateGraph` 自建节点**；不采用 `create_agent`、`HumanInTheLoopMiddleware`、`SummingMiddleware` | ① 旧版事件序、轮次语义、确认卡载荷（`ConfirmRequest{tool,args,reason}` / `ConfirmResult{approved,reason,args}`）是产品契约，中间件的 `action_requests` / `decisions(approve/edit/reject/respond)` 载荷与之不同（已核实）；② 预算守卫、压缩口径、权限三档必须作为显式节点可控；③ 低阶 API 变动面最小（`StateGraph` + `interrupt` 自 0.2 起稳定） |
| K2 | 流式 API 选型 | **主路：`graph.astream(input, config, stream_mode=["messages","custom","updates"], version="v2")`**；备选/升级：`graph.astream_events(..., version="v3")` | v2 `StreamPart`（`{type, ns, data}`）自 1.1 起格式完全文档化，多模式单流、到达顺序严格，interrupt 在 `updates` 的 `__interrupt__` 键；v3（1.2 引入）投影更友好（`stream.messages`/`.interrupts`/`.interrupted`）但原始通道载荷形状文档尚薄。**T01 spike 两路都跑**，桥接层隔离，M2 可切 v3。LangChain Runnable 的旧 `astream_events(v1/v2)`（`on_chat_model_stream` 事件字典）**不使用** |
| K3 | 确认中断粒度 | **一个 interrupt 携带 N 个 `ConfirmRequest` 列表**，CLI 逐张确认后一次 `Command(resume=[ConfirmResult,...])` | 对齐旧版"先 `tool_call_start`×N，再逐个确认"的顺序；避免节点内多次 `interrupt()` 的按索引重放规则；并行节点各自 interrupt 会触发"一个答案对两个中断"的歧义（已核实需按 interrupt id 字典恢复，复杂度高） |
| K4 | 系统提示词是否入 state | **不入** `messages`；`llm` 节点每轮以 `SystemMessage` 组装 | 工具清单 / 待办 / 环境层每轮可变；与旧版 `system_static` 口径一致；压缩与 hydrate 不用处理系统消息 |
| K5 | 压缩实现 | ✅ **最终结论：回退自研 `compact` 节点**（2026-12-08 T01 spike (j) 实证后按 §10 R14 门禁回退；用户曾选内置摘要，实证不达标） | 实证证据（`docs/spike-langgraph-api.md` L417–421）：内置摘要 `keep` 仅接受单个 ContextSize、无「6 轮」口径、`fraction` 以模型 max input tokens 为基准而非项目 `window_tokens=128000`、不发射 `compact_start/done`、摘要替换消息历史而非写 `summary+summary_upto`，事件快照与 D4 无法对齐。**恢复原推荐**：自研 `compact` 节点，平移旧版 `_split_turns`/`_turn_digest` 确定性摘要（无 LLM 调用），产物落 `summary+summary_upto`，阈值 80%/55%/6 轮 |
| K6 | tools 节点 | **自研薄节点**（R4 结论） | 框架 `ToolNode` 已核实：`asyncio.gather` 无 `return_exceptions`、默认只捕获 `ToolInvocationError`、无并发上限/互斥注入点、无 resume 去重；自研 ≈100 行即可满足 `tool_result` 事件携错误码、按输入顺序、互斥/上限 |
| K7 | 检查点存储 | ✅ **已确认**：M1 `InMemorySaver`；M2 `AsyncSqliteSaver` → `~/.delta-lg/checkpoints.db`（与 `agent.db` 分文件，Q4 已采纳） | 与 PRD 分期一致；分文件避免业务 migration 与检查点表互相干扰 |
| K8 | 业务库 / 检查点关系 | 业务库为产品真相；检查点为运行态 | hydrate 规则与预算重建见 §2.8（新决策 N5） |
| K9 | 包 / 模块命名 | PyPI 根 `delta-agent-langgraph`；分发包 `delta-agent-langgraph-{shared,core,cli,host}`；**模块名 `delta_agent_langgraph_{shared,core,cli,host}`** | 与旧版模块 `delta_agent_shared` / `delta_agent_core` 彻底不同名，避免对照测试时同环境安装两版发生导入冲突（新决策 N2） |
| K10 | uv workspace 分包 | `packages/{shared,core,cli,host}`，依赖单向 `cli/host → core → shared` | 对齐 PRD「uv workspace 分包建议」与旧版分层；shared 不依赖 langchain/langgraph，CLI 不直接 import langgraph |

### 1.4 与旧版自研方案的对照（哪些被框架替代、哪些保留）

| 旧版模块 | 处置 | 新版落点 | 理由 |
|----------|------|----------|------|
| `engine/react.py` ReAct 主循环 | **框架替代** | `graph/builder.py` 节点与条件边 | 循环 = 图；轮次上限 / 预算守卫 / 自愈重试以节点内逻辑保留语义 |
| `llm/sse.py`、`llm/toolcall_accum.py`、`llm/providers/*` | **框架替代（删除）** | `langchain-anthropic` / `langchain-openai` | SSE 解析、ToolCall 分片累积由 ChatModel 承担 |
| `llm/fake.py` FakeProvider | 保留（换形态） | `llm/fake.py` → `FakeChatModel(BaseChatModel)` | 零网络 E2E 核心；剧本语义不变 |
| `tools/registry.py` 的 `execute_all` 挂起-恢复确认 | **机制替代** | `graph/nodes/confirm.py` 用 `interrupt()` | 三端统一 |
| `tools/{base,permissions,sandbox}.py` + `builtin/*` | **保留** | `tools/*`（平移语义，重写） | 产品策略层与安全防线 |
| `context/{budget,compressor,token_est}.py` | 保留（压缩产物形态偏离） | `context/*` + `graph/nodes/{guard,compact}.py` | 预算进 state；压缩改投影 |
| `prompts/*` | 保留 | `prompts/*` | 纯产品内容 |
| `session/{db,migrations,store}.py` | 保留 | `session/*` | 业务数据口径不变 |
| `session/service.py` 的 resume（仅恢复历史） | **框架替代（增强）** | `runtime/runner.py` + 检查点 | 断点续跑 |
| `mcp/manager.py` 自研连接管理 | 接入层替代 | `langchain-mcp-adapters` + `mcp/attach.py` 改名桥接 | 工具名 `mcp__<server>__<tool>` 需自行改名（adapters 默认无前缀，已核实） |
| `cli/*` | 保留 | `cli/*` | 命令行与渲染是产品资产；确认卡改为「消费 `confirm_request` 事件 → 产出 `Command(resume=...)`」 |

---

## 2. 状态图设计

### 2.1 图总览

```mermaid
flowchart TD
    S([START]) --> G[guard<br/>预算守卫 + 轮次 +1]
    G -- stop_reason≠'' --> F[finish<br/>usage_summary / error / done]
    G -- ok --> L[llm<br/>组装 system + 工作集投影<br/>模型流式 + usage 入账]
    L -- stop_reason≠'' --> F
    L -- 无 tool_calls --> F
    L -- 有 tool_calls --> GA[gate<br/>tool_call_start×N<br/>参数解析 + 权限三档判定]
    GA -- 全部 allow/已裁决 --> T
    GA -- 含 confirm / ask_user --> C[confirm<br/>interrupt(requests)<br/>→ Command(resume=[...])<br/>→ 写入裁决]
    C --> T[tools<br/>并行执行<br/>write 文件互斥 / run_command ≤2]
    T --> CP[compact<br/>≥80% 触发滚动摘要]
    CP --> G
    F --> E([END])
```

节点数 7：`guard`、`llm`、`gate`、`confirm`、`tools`、`compact`、`finish`。边全部线性 + 3 条条件边（guard 后、llm 后、gate 后）。

### 2.2 State schema（`graph/state.py`）

```python
class BudgetState(TypedDict, total=False):
    input_tokens: int
    output_tokens: int
    cost: float          # 旧版口径：Usage 无 cost 字段，恒 0.0；保留位
    warned: bool         # 80% 预警是否已发（每 run 一次）

class ToolPlan(TypedDict):
    call_id: str
    name: str
    arguments: str                 # ToolCall.arguments 原始 JSON 串（事件载荷用）
    args: dict[str, Any] | None    # 解析后参数；None = 非法 JSON
    action: Literal["execute", "resolved"]
    resolved: dict[str, Any] | None  # ToolResult.model_dump(by_alias=True)，action=resolved 时有值

class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]   # 唯一需要 reducer 的通道
    turn: int                    # 当前轮次（guard 节点 +1）
    budget: BudgetState          # 运行时预算镜像（随检查点恢复）
    plan: list[ToolPlan]         # gate 产出 → confirm 补裁决 → tools 消费
    needs_input: bool            # gate → confirm 的条件边依据
    stop_reason: str             # "" | "max_turns" | "budget" | "provider_error"
    stop_note: str               # 终止摘要文案（旧版 _finish 的 note）
    stop_error: dict[str, Any] | None  # AgentError dump
    heals: int                   # 自愈重试计数（旧版 heals 局部变量，进 state 便于断点后延续）
    todos: list[dict[str, str]]  # todo_write 共享待办（PRD P0-03「进图状态」）
    summary: str                 # 滚动摘要（【历史压缩摘要】前缀）
    summary_upto: int            # 摘要覆盖的 messages 前缀长度；工作集 = messages[summary_upto:]
    permission: PermissionState  # ✅ 2026-12-08 拍板：权限状态入图状态，随检查点恢复（原设计放 RunLimits 不入 state，已废止）
    in_flight: InFlightState     # ✅ 2026-12-08 拍板：在途调用标记/幂等键（PRD R2 / D-1），避免 llm 重调扣费与 tools 重跑副作用
```

**新增状态类型（决策回写 2026-12-08）**：

```python
class PermissionState(TypedDict):
    mode: Literal["plan", "default", "yolo"]  # 恢复时以此为准，不再取 resume 参数
    yolo_armed: bool
    allowlist: list[str]

class InFlightState(TypedDict, total=False):
    llm_call_id: str | None      # 在途 LLM 调用幂等键；恢复时若响应已落 usage 表则跳过重调
    llm_settled: bool            # 该调用是否已计费落库（以 usage 表为准）
    tool_call_ids: list[str]     # 在途工具调用 id；恢复时按 id 查 ToolResult 表，已落库则直接回放、不重跑
```

**Reducer 约定**：图是线性的，同一 super-step 只有一个节点写状态，因此除 `messages` 用 `add_messages`（按 id 合并、追加）外，其余通道用默认 LastValue 即可，**禁止**在并行分支中写同一通道（M3 子图也须遵守）。所有 state 值必须可 JSON/msgpack 序列化（pydantic 模型在入 state 前 `model_dump(by_alias=True)`），`ToolContext`（含 `asyncio.Event`）、模型实例、锁表等**不入 state**，由图工厂闭包持有。

> **M3 reducer 例外清单（T09 回写，A5-3/B3-3）**：并行分支写入仅限以下通道，均为显式 reducer：
> - `AgentState`（react）：`messages`（add_messages）——唯一例外；
> - `ModeState`（模式图，§2.10）：`node_results`（`operator.add`）——Send 并行 worker 的**唯一**归集通道；
> - `ModeState.mode_usage` 为 LastValue **无 reducer**：planner/checker 逐次读改写（不同 super-step 单写者），finish 聚合全量 usage（裁决-2）；
> - 其余一切通道维持 LastValue 单写者纪律；违反即 `InvalidUpdateError`（`tests/unit/graph/test_parallel_channels.py` 验收）。

**运行限制（不入 state，由 `RunLimits` 闭包注入）**：`max_turns=50`、`token_budget=200_000`、`cost_budget=5.0`、`warn_pct=0.8`、`heal_retries=2`、`window_tokens=128_000`、`trigger_pct=0.8`、`target_pct=0.55`、`keep_recent_turns=6`、`project_root`、`session_id`、`project_id`、`model_name`。

> **变更（2026-12-08）**：`PermissionPolicy(mode, yolo_armed, allowlist)` 已从 `RunLimits` 移入 `AgentState.permission`，随检查点恢复（D-2）。预算/todo/压缩/权限四类状态现统一随检查点恢复；`resume` 参数不再覆盖权限口径。阈值类（`trigger_pct` / `target_pct` / `keep_recent_turns`）因 Q5 用户改选 LangChain 内置摘要需在 T01 spike 中实证可配置性，若不可配置则回退自研节点。

### 2.3 节点职责

| 节点 | 输入 | 行为（按序） | 输出 | 副作用 | custom 事件 |
|------|------|--------------|------|--------|-------------|
| `guard` | `budget` `turn` | ① `pct = max(tokens/token_budget, cost/cost_budget)`；② `pct ≥ 1` → `stop_reason="budget"`、`stop_note=旧版耗尽文案`；③ 否则 `pct ≥ 0.8` 且未 warned → warned=True；④ `turn+1 > max_turns` → `stop_reason="max_turns"`；⑤ 否则 `turn += 1` | `turn` `budget` `stop_*` | 无（纯计算，可安全重跑） | `budget_warning(turn, used_pct)`；内部标记 `{"type":"turn","turn":n}`（桥接层用，非 AgentEvent） |
| `llm` | `messages` `summary*` `turn` `budget` `todos` `heals` | ① `PromptAssembler.assemble(PromptContext)` → SystemMessage；② 工作集投影（§2.9）；③ `model.bind_tools(lc_tools).astream(msgs)`；逐 chunk 累加，捕获 `usage_metadata`；④ 可重试错误且本节点未流出内容帧且 `heals ≤ heal_retries` → 追加旧版同款「[系统] 上游流式调用失败…已自动重试」HumanMessage 重试；⑤ 不可重试 → `stop_reason="provider_error"` + `stop_error` | `messages`（AIMessage / 重试提示）、`budget`（累加）、`heals`、`stop_*` | **模型调用（唯一扣费点）**；无 interrupt | `usage(turn, usage)`（桥接层落 usage 表） |
| `gate` | 最新 AIMessage.tool_calls | 对每个 call：发 `tool_call_start` → 解析参数（非法 → resolved invalid_args）→ 未知工具（resolved unknown_tool）→ `PermissionGateway.check`：deny → resolved permission_denied；confirm → 待确认；allow / `ask_user` → 待输入或执行；编辑后参数在 confirm 节点复验 | `plan` `needs_input` | 无 | `tool_call_start(turn, call)` ×N |
| `confirm` | `plan` `needs_input` | **首条语句** `answers = interrupt({"kind":"delta_confirm","requests":[ConfirmRequest...]})`；把 answers 按序映射回 plan：approved → `action=execute`（有 `args` 则替换并复验 required）；rejected → resolved rejected_by_user；`ask_user` → resolved(answer) | `plan` `needs_input=False` | 无（interrupt 之前零工作） | 无（由桥接层从 interrupt 合成 `confirm_request`） |
| `tools` | `plan` `todos` | 过滤 `action=execute` 的调用 → `ToolRegistry.execute_batch`（§2.7）→ 与 resolved 结果**按输入顺序**合成 ToolMessage 列表；`todo_write` 的新待办写回 `todos` | `messages`（ToolMessage×N）`todos` | 文件写入 / 子进程 / 网络（**全部位于 interrupt 之后**） | `tool_result(turn, result)` ×N |
| `compact` | `messages` `summary*` | 工作集 tokens ≥ 80% 窗口 → **⚠️ Q5 用户改选 LangChain 内置摘要**（原为平移旧版 `_split_turns`/`_turn_digest` 自研摘要；阈值/载荷可配置性由 T01 spike (j) 实证，不达标则回退自研节点，见 §10 R14），逐轮压至 < 55%；写 `summary` `summary_upto`；无收益不触发 | `summary` `summary_upto` | 内置摘要调用若产生 usage 须计入 budget | `compact_start(turn, before_tokens)` / `compact_done(turn, after_tokens, text=summary)` 载荷对齐旧版 |
| `finish` | `stop_*` `budget` `turn` | 按 stop_reason 发终止序列（§2.6 表尾「终止序列」） | 无 | 无 | `text_delta(note)` / `error` / `usage_summary` / `done` |

### 2.4 interrupt 确认流（R2 规避）

```mermaid
sequenceDiagram
    autonumber
    participant GA as gate 节点
    participant C as confirm 节点
    participant LG as LangGraph 运行时
    participant CK as Checkpointer
    participant BR as EventBridge
    participant CLI as CLI 确认卡
    GA->>GA: tool_call_start×N（custom）→ 判定 2 个 confirm
    GA-->>LG: {plan, needs_input=True}
    LG->>C: 条件边进入 confirm（节点首次执行）
    C->>LG: interrupt({kind, requests:[ConfirmRequest×2]})
    LG->>CK: 保存检查点（state 含 plan，task 记录 2 个 Interrupt）
    LG-->>BR: 流结束，updates 含 __interrupt__
    BR-->>CLI: confirm_request ×2（逐张，顺序 = plan 顺序）
    CLI->>CLI: 卡 1 允许 → 卡 2 拒绝
    CLI->>LG: graph.astream(Command(resume=[ConfirmResult(approved), ConfirmResult(rejected)]), 同 config)
    LG->>C: **从头重跑 confirm 节点**（interrupt 为首句，直接返回 resume 值）
    C-->>LG: {plan 已含裁决, needs_input=False}
    LG->>LG: 进入 tools（gate 不重跑 → tool_call_start 不重复）
```

要点：① `interrupt()` 之前零工作、零事件，重跑幂等；② `tool_call_start` 在 `gate` 发射（gate 无 interrupt，不重跑），保证事件序 `tool_call_start×N → confirm_request×k → tool_result×N` 与旧版一致；③ 工具副作用全在 `tools` 节点，位于 interrupt 之后；④ headless：桥接层遇 interrupt 无确认通道 → 直接 `Command(resume=[ConfirmResult(approved=False)...])`，对齐旧版 fail-safe 自动拒绝。

### 2.5 断点续跑流程（M2，`runtime/runner.py`）

```mermaid
flowchart TD
    A[delta-lg resume id] --> B[snapshot = graph.aget_state config thread_id=id]
    B --> C{snapshot.next 非空?}
    C -- 是：有未完成运行 --> D{snapshot.tasks[*].interrupts 非空?}
    D -- 是 --> E[桥接层重现 confirm_request×k<br/>CLI 逐张确认] --> F[astream Command resume=[...], config]
    D -- 否 --> G[astream None, config<br/>从 snapshot.next 节点继续]
    C -- 否：运行已结束/无线程 --> H{snapshot.values.messages 为空?}
    H -- 是（新进程 + 内存检查点丢失） --> I[业务库加载历史 + 新消息<br/>作为 input 首次 astream]
    H -- 否 --> J[仅新消息作为 input astream<br/>add_messages 追加]
    F --> K[EventBridge → 落库/渲染]
    G --> K
    I --> K
    J --> K
```

- `thread_id = sessionId`，`checkpoint_ns = ""`。
- ~~恢复后的权限策略、模型、预算上限以 resume 时参数为准~~ **已废止（2026-12-08 D-2）**：权限策略改由 `state.permission` 随检查点恢复，**不再以 resume 参数为准**；模型、预算上限仍以 CLI 参数为准（§9.2 N6）。`resume --permission` 不再覆盖权限；预算 `state.budget` 随检查点恢复。
- 预算：`state.budget` 随检查点恢复；hydrate 路径下由 `usage` 表按会话求和重建。

### 2.6 流式事件映射表（stream_mode → AgentEvent，覆盖全部 11 类）

桥接层消费 `astream(input, config, stream_mode=["messages","custom","updates"], version="v2")`，按到达顺序逐个 `StreamPart` 处理：

| AgentEvent.type | 来源 StreamPart | 产生节点 / 触发条件 | 字段填充 | 备注 |
|-----------------|-----------------|---------------------|----------|------|
| `text_delta` | `messages`：`AIMessageChunk` 的文本块（`content_blocks` 中 `type=="text"`，或 `content` 为 str） | `llm`（逐 token） | `turn=当前轮`（来自 `guard` 的内部标记 custom `{"type":"turn"}`）、`text=块文本` | 只取 `metadata["langgraph_node"]=="llm"` 的 chunk（排除压缩摘要等非模型流） |
| `text_delta` | `custom` | `finish`：终止摘要 note | `turn`、`text=note` | 旧版 `_finish(note)` 同款：预算耗尽 / 取消 / 上游失败 / 轮次上限 |
| `thinking_delta` | `messages`：reasoning 块（`content_blocks` 中 `type=="reasoning"`） | `llm` | `turn`、`text` | Anthropic thinking 在 `langchain-anthropic` 1.9 下的块形态**需实证**；无 thinking 的 Provider 不产生 |
| `tool_call_start` | `custom` | `gate`，每个 tool_call 一条（含将被拒绝的） | `turn`、`call={id,name,arguments}`（`ToolCall.model_dump(by_alias=True)`） | 与旧版一致：先 ×N 再确认 |
| `tool_result` | `custom` | `tools`，全部完成后按输入顺序 ×N | `turn`、`result={callId,ok,output,error}` | `error` 携旧版错误码：`permission_denied` `rejected_by_user` `unknown_tool` `invalid_args` `sandbox_error`… |
| `confirm_request` | `updates` 中 `__interrupt__` 键的 `Interrupt.value` | `confirm` 节点 interrupt | `turn`、`request={id,tool,args,reason}`，按 `requests` 顺序 ×k | **由桥接层合成**（节点内不发，避免重跑重复）；**2026-12-08 D-3：`ask_user` 不再复用本事件**——headless 下 `ask_user` 产出旧版同款 `fail` 错误，仅高危工具确认发本事件（见 §9.2 N11） |
| `budget_warning` | `custom` | `guard` | `turn`、`used_pct` | 预警（≥80%）与耗尽（≥100%）同事件类型，桥接层以 `used_pct ≥ 1.0` 置 `budget_exhausted` |
| `compact_start` | `custom` | `compact` | `turn`、`before_tokens` | |
| `compact_done` | `custom` | `compact` | `turn`、`after_tokens`、`text=summary` | 原始消息不删除 |
| `usage_summary` | `custom` | `finish` | `turn`、`usage={inputTokens,outputTokens,cost}` | 累计值来自 `state.budget` |
| `error` | `custom` | `finish`（`stop_reason ∈ {max_turns, provider_error}`） | `turn`、`error={message,retriable,fatal}` | 轮次上限文案「已达最大轮次上限 N，终止运行」为 headless 退出码 3 的判定契约 |
| `done` | `custom` | `finish` | `turn`、`usage` | **每个 AgentEvent 流的最后一个事件**，任何路径都要发（见下） |

**终止序列（与旧版 `_finish` 逐一对齐）**

| 路径 | 序列 |
|------|------|
| 正常结束（无 tool_calls） | `usage_summary` → `done` |
| 预算耗尽（guard） | `budget_warning(used_pct≥1)` → `text_delta(note)` → `usage_summary` → `done` |
| 轮次上限 | `error(「已达最大轮次上限…」)` → `text_delta("已达最大轮次上限")` → `usage_summary` → `done` |
| 上游失败 | `error(retriable=…)` → `text_delta("上游调用失败，终止")` → `usage_summary` → `done` |
| 用户取消（Ctrl-C） | **桥接层**在 `CancelledError/KeyboardInterrupt` 时合成：`text_delta("运行已被用户取消")` → `usage_summary` → `done`；检查点停留在最后完成的节点，`resume` 可续 | 
| 节点未捕获异常（缺陷） | 桥接层合成 `error(fatal=True)` → `usage_summary` → `done` |

**turn 计数**：`guard` 节点 `+1` 并写入 state；桥接层维护 `current_turn`，custom 事件自带 `turn` 字段校验一致。
**usage 入账**：`llm` 节点每次模型调用结束（含错误/取消路径已收到的部分 usage）发 custom `usage` → 桥接层立即 `SessionStore.append_usage`；预算 `state.budget` 同步累加（宁可多记不少记）。
**abort**：CLI 取消消费 → 图运行被取消 → 桥接层合成终止序列；不做图内 abort 通道（旧版 `ToolContext.abort` 的 `asyncio.Event` 仍保留给工具内部轮询，由 runner 在取消时 set）。
**忽略的框架事件**：`values` / `checkpoints` / `tasks` / `debug` 不订阅；`updates` 仅用于 `__interrupt__` 识别与落库时的节点级消息同步。

### 2.7 并行工具执行（R4 结论）

**结论：自研 `tools` 节点 + `ToolRegistry.execute_batch`**，不用框架 `ToolNode` 执行。理由（源码核实）：

1. `ToolNode` 并行用 `asyncio.gather` 且无 `return_exceptions`；默认 `handle_tool_errors` 只捕获 `ToolInvocationError`，其他异常直接炸掉整轮并丢弃兄弟结果——与旧版「工具失败不中断主循环、作为 Observation 回喂」相悖；传 `handle_tool_errors=True` 可缓解但错误码丢失。
2. 无并发上限注入口、无按文件互斥钩子；并行工具中首个 `GraphInterrupt` 会取消兄弟协程。
3. 无 resume 去重：按最新 AIMessage 的 tool_calls 无条件执行。
4. `tool_result` 事件需携旧版错误码与顺序语义。

实现（平移旧版 `registry.py` 口径）：

```python
async def execute_batch(self, plans: list[ToolPlan], ctx: ToolContext) -> list[ToolResult]:
    results: list[ToolResult | None] = [None] * len(plans)
    async with asyncio.TaskGroup() as tg:           # 结构化并发；单工具异常已在 _execute_one 内封装
        for i, p in enumerate(plans):
            if p["action"] == "execute":
                tg.create_task(self._run_one(i, p, ctx, results))
    return [r or p["resolved"] for r, p in zip(results, plans)]   # 按输入顺序回填
```

- **同文件写互斥**：`write_file` / `edit_file` 以 **沙箱 resolve 后的绝对路径**为键取 `asyncio.Lock`（键必须在 resolve 之后，防 `./a/../b` 别名绕过）。
- **`run_command` 并发上限**：全局 `asyncio.Semaphore(2)`（`CMD_CONCURRENCY`，旧版常量）。
- 锁表与信号量归 `ToolRegistry` 实例（会话级，进程退出即释放，与旧版一致）。
- `ask_user` 永不到达 tools（在 `confirm` 节点已裁决）；`todo_write` 由 tools 节点特例回写 `state.todos`。
- 框架侧仍需 LangChain `StructuredTool` 形态的工具清单（`name/description/args_schema`）仅用于 `model.bind_tools()`；`AgentTool → StructuredTool` 的转换放 `tools/registry.py::to_langchain_tools()`（JSON Schema dict 直接作 `args_schema`，**需实证**各家 ChatModel 接受度）。

### 2.8 持久化与 hydrate

| 数据 | 位置 | 写入时机 | 读取时机 |
|------|------|----------|----------|
| messages（user/assistant/tool） | `~/.delta-lg/agent.db` | 桥接层按事件实时落库（`tool_result` 时先 flush 持 tool_calls 的 assistant 行，对齐旧版 DB 序列约束） | `resume` hydrate |
| usage | 同上 | `usage` custom 事件 | 预算重建、headless 报告 |
| compactions | 同上 | `compact_done` 事件 | `replay`（M4） |
| 运行态（state） | M1 内存 / M2 `~/.delta-lg/checkpoints.db` | 每节点结束后由框架落盘 | `resume`、`aget_state` |

`AgentService.send(session_id, text)`：① user 消息落库；② `runner.run()`；③ 消费 AgentEvent 流：落库 + `yield` 给 CLI。`AgentService.resume_pending(session_id)`（M2）：若线程有未完成运行 → 返回待确认请求列表与继续句柄。

### 2.9 工作集投影（llm 节点）

```
working_set = [SystemMessage(assembled)]
            + ([HumanMessage(summary)] if summary else [])
            + state.messages[summary_upto:]
```

`summary_upto` 必须落在轮次边界（旧版 `_split_turns`：user 消息或带 tool_calls 的 assistant 开启新一轮）。压缩前后 token 估算口径沿用 `token_est.py`（CJK 1 tok/字、其余 3 chars/tok、每条 +4、每个 tool_call +8）。

> **Q5 最终结论（2026-12-08 T01 spike (j) 后）**：内置摘要实证不达标，已按 §10 R14 门禁**回退自研 `compact` 节点**。上式投影机制恢复原设计：自研 `compact` 节点平移旧版 `_split_turns`/`_turn_digest` 确定性摘要（无 LLM 调用），产物落 `summary + summary_upto`，阈值 80%/55%/6 轮与 `compact_*` 事件载荷逐项对齐旧版。证据见 `docs/spike-langgraph-api.md` L417–421 / L475–479。

### 2.10 模式子图（M3/T09，`graph/modes/`）

plan_execute / multi_agent 共用一套编排底座（`modes/state.py` `ModeState`），复用 react 七节点编译图作为 worker 执行单元（**预案形态**：wrapper 节点 `ainvoke` 子图 + 手动确定性 `checkpoint_ns = worker:{agent}:{nonce}`，spike (m) 主案 output 投影证伪后启用）。**不复刻**旧版 Worker Pool claim/租约/心跳（A5-3 裁决）：并行调度由 LangGraph `Send` 承担，`tasks` 表降级为产品记录（PlanTaskStore 状态机 queued→running→completed|failed，failed→queued 返工）。

图布线（`modes/plan_execute.py` / `modes/multi_agent.py`）：

```
plan_execute: START→planner→dispatch ⇉[Send×worker层]⇒ worker→collect ⇉…⇒ finish→END
multi_agent:  START→orchestrator→dispatch ⇉ worker→collect ⇉ checker ⇉…⇒ finish→END
```

- **dispatch / collect / checker 出边一律条件边**（`make_send_router`）：节点只返回纯 state 更新，路由器按 `stop_reason` / `pending` 判定 → `[Send("worker", …)]` 或终止节点（finish / checker）。**禁用** `Command(goto=[Send])` 与静态出边并存——实验证实 goto 与静态边同 super-step 并发触发（见 spike 文档 M3 补充实证）。
- **事件契约**：worker 子图事件 `agent` 标签非空（`plan-execute:{seq}` / `multi-agent:{seq}`），主图事件恒 None；worker 级 done/usage_summary 由桥接抑制，全流唯一 mode 级 done（红线 2）。
- **会话隔离**：`session_id` 经运行 config（`runner.config` 写入 configurable）注入 dispatch/collect/checker，不烘焙进缓存图（Bug-2 修复）；`limits.session_id` 仅作无 config 直跑的回退。
- **usage 全量口径**（裁决-2，对齐旧版）：`finish` 聚合 = worker `node_results` 份额 + `mode_usage` 通道（planner/编排/checker 份额）；usage_summary、usage 表、headless 报告三处一致，hydrate 预算重建不低估。
- **失败语义**：plan_execute 的 collect 失败即级联取消下游（`cancel_blocked`）+ stop（exit 2）；multi_agent 的 collect 不提前 stop（`stop_on_failure=False`），failed 交 checker 裁决——verdict fail 且有返工计划 → failed→queued + 追加节点第二轮 Send（默认 1 轮）；轮次用尽/无计划 → 收口时 settle `cancel_blocked` + error（裁决-1）。
- **退出码**：模式运行沿用 0–5 全协议；环检测（topo 成环）→ error（exit 2）；worker 轮次上限 error 事件含契约文案 → exit 3。

---

## 3. 文件列表（相对路径，uv workspace）

```
delta-agent-langgraph/
├── pyproject.toml                          # workspace 根：成员、dev 依赖组、ruff/mypy/pytest 配置
├── uv.lock
├── README.md                               # 含「三版并存 / 人工迁移指引」
├── packages/
│   ├── shared/                             # delta-agent-langgraph-shared
│   │   ├── pyproject.toml
│   │   └── src/delta_agent_langgraph_shared/
│   │       ├── __init__.py
│   │       ├── events.py                   # AgentEvent（11 类，字段与旧版逐一相同，禁止私加）
│   │       ├── types.py                    # ToolCall/ToolResult/Message/Usage/UsageSummary/ConfirmRequest/AgentError/RunContext
│   │       │                               # 注：旧版 ToolResult.meta / SessionKind.router 属 T10（M5）P1 范围，M1–M2 有意裁剪
│   │       ├── config.py                   # DIR_NAME=".delta-lg"、FILES、ConfigDirs（隔离红线实现点）
│   │       └── errors.py                   # DeltaError 分层 + 退出码 0–5 契约
│   ├── core/                               # delta-agent-langgraph-core
│   │   ├── pyproject.toml                  # 依赖 langgraph / langchain-core / langchain / provider 包
│   │   └── src/delta_agent_langgraph_core/
│   │       ├── __init__.py
│   │       ├── graph/
│   │       │   ├── __init__.py
│   │       │   ├── state.py                # AgentState / BudgetState / ToolPlan / RunLimits / initial_state()
│   │       │   ├── builder.py              # build_react_graph(model, registry, limits, assembler, compressor, checkpointer)
│   │       │   ├── emit.py                 # 节点侧 custom 事件封装 emit(kind, **fields)；内部 turn 标记
│   │       │   ├── bridge.py               # EventBridge：astream(v2 多模式) → AsyncIterator[AgentEvent]；interrupt 合成；取消合成
│   │       │   └── nodes/
│   │       │       ├── __init__.py
│   │       │       ├── guard.py            # 预算守卫 + 轮次
│   │       │       ├── llm.py              # system 组装 + 工作集投影 + 流式 + 自愈重试 + usage
│   │       │       ├── gate.py             # tool_call_start + 参数解析 + 权限判定 → plan
│   │       │       ├── confirm.py          # interrupt(requests) → 裁决写入 plan
│   │       │       ├── tools.py            # 并行执行 + tool_result 事件 + todos 回写
│   │       │       ├── compact.py          # 滚动摘要 + compact_* 事件
│   │       │       └── finish.py           # 终止序列
│   │       ├── runtime/
│   │       │   ├── __init__.py
│   │       │   ├── checkpointer.py         # make_checkpointer("memory"|"sqlite", path)
│   │       │   └── runner.py               # AgentRunner：thread config、hydrate、run / resume / continue_after_confirm、取消
│   │       ├── llm/
│   │       │   ├── __init__.py
│   │       │   ├── factory.py              # build_chat_model(provider cfg | env 链) → BaseChatModel；四家 preset
│   │       │   ├── fake.py                 # FakeChatModel(BaseChatModel)：scripted / error / burn
│   │       │   └── chunks.py               # AIMessageChunk → 文本块/reasoning 块/usage 的归一读取
│   │       ├── tools/
│   │       │   ├── __init__.py
│   │       │   ├── base.py                 # AgentTool / ToolContext / ToolDanger / ConfirmResult / TodoItem / ok / fail
│   │       │   ├── registry.py             # ToolRegistry：register / definitions / to_langchain_tools / execute_batch（锁 + 信号量）
│   │       │   ├── permissions.py          # TOOL_CAPABILITY / PermissionPolicy / PermissionGateway.check（纯函数，不再挂起）
│   │       │   ├── sandbox.py              # PathSandbox / command_allowlist（含 N10 复合命令防御）
│   │       │   └── builtin/                # read_file write_file edit_file list_dir glob_search grep_search
│   │       │       ├── __init__.py         #   run_command run_tests web_fetch todo_write ask_user（11 个）
│   │       │       └── *.py
│   │       ├── context/
│   │       │   ├── __init__.py
│   │       │   ├── budget.py               # BudgetPolicy：pct 计算（纯函数）+ 文案
│   │       │   ├── compressor.py           # working_set_tokens / split_turns / build_summary（口径平移旧版）
│   │       │   └── token_est.py
│   │       ├── prompts/
│   │       │   ├── __init__.py
│   │       │   ├── assembler.py            # L1–L7 + 静态段 hash 缓存 + 模式段
│   │       │   ├── layers.py
│   │       │   ├── overrides.py            # 内置 < 项目级 .delta-lg/agent.md < 会话级；Identity locked
│   │       │   └── mode_prompt.py
│   │       ├── providers/
│   │       │   ├── __init__.py
│   │       │   ├── registry.py             # models.json CRUD / default / test
│   │       │   ├── keystore.py             # keyring 优先 + AES-256-GCM 兜底（enc:v1:<iv>:<tag>:<data>）
│   │       │   └── resolver.py             # DELTA_FAKE_PROVIDER > --provider > DELTA_PROVIDER > Key 环境变量 > models.json
│   │       ├── mcp/
│   │       │   ├── __init__.py
│   │       │   ├── config.py               # mcp.json 读写（用户级 < 项目级，格式对齐旧版）
│   │       │   └── attach.py               # MultiServerMCPClient 常驻会话 → load_mcp_tools → 改名 mcp__<server>__<tool> → registry
│   │       └── session/
│   │           ├── __init__.py
│   │           ├── db.py                   # aiosqlite + WAL
│   │           ├── migrations.py           # PRAGMA user_version
│   │           ├── store.py                # projects / sessions / messages / usage / compactions
│   │           └── service.py              # AgentService：open/send/resume/list + 事件落库 + 预算重建
│   ├── cli/                                # delta-agent-langgraph-cli（命令 delta-lg）
│   │   ├── pyproject.toml
│   │   └── src/delta_agent_langgraph_cli/
│   │       ├── __init__.py
│   │       ├── main.py                     # typer app：chat / run / resume / models / mcp / serve / replay
│   │       ├── runtime.py                  # RunOptions / build_policy / create_service（Provider 链装配）
│   │       ├── repl.py                     # REPL：消费 AgentEvent 流 + 中断后确认循环
│   │       ├── confirm_card.py             # Rich 确认卡：ConfirmRequest → ConfirmResult（允许/编辑/拒绝）；ask_user 渲染提问
│   │       ├── headless.py                 # --json 骨架 + 退出码（M1 0/1；M3 全协议）
│   │       ├── ui/renderer.py              # text/thinking/tool/compact 流式渲染
│   │       └── commands/
│   │           ├── __init__.py
│   │           ├── chat.py                 # chat [任务] --json --provider --model --permission --yolo --max-cost --max-turns --mode
│   │           ├── run.py                  # run "任务" --json
│   │           ├── resume.py               # resume [id] --list（M2：断点续跑 + 未决确认重现）
│   │           ├── models.py               # models list/add/remove/default/test（M2）
│   │           ├── mcp.py                  # mcp add/list/remove --transport stdio|http（M2）
│   │           ├── serve.py                # serve --port 8108（M4：uvicorn 托管 host）
│   │           └── replay.py               # replay <session-id>（M4：任务时间线只读回放）
│   └── host/                               # delta-agent-langgraph-host（M4 Web host）
│       ├── pyproject.toml                  # fastapi>=0.115,<0.116 + uvicorn[standard]>=0.34,<0.35
│       └── src/delta_agent_langgraph_host/
│           ├── __init__.py
│           ├── wire.py                     # WireAdapter：core AgentEvent → TS HubEvent 16 项字段整形单点（红线 1 配套）
│           ├── sse.py                      # SseChannel：data: <json>\n\n 帧 + : ping 15s 心跳 + 队列满丢帧（after 自愈）
│           ├── static.py                   # StaticHost：MIME 表 + .gz 命中 + SPA fallback + 逃逸防护
│           ├── hub.py                      # SessionHub：202 后台任务表 / 订阅者 / pending confirm·ask / abort·pause 语义
│           ├── dto.py                      # TS DTO 映射（SessionRow 补 kind 等 / MemoryItem 固定维度 / tool 摘要化）
│           ├── http.py                     # error_response（{"error"} 形状）/ read_json_body / deps_of
│           ├── deps.py                     # HostDeps / build_deps（resolver 链 + MCP 降级 + hub ask_user_factory）
│           ├── app.py                      # create_app（路由注册 + 错误 handlers + 鉴权中间件 + catch-all）
│           └── routes/                     # projects / sessions / session_actions / search / memory / skills / system
├── tests/
│   ├── conftest.py                         # 隔离 HOME/USERPROFILE 夹具；keyring 禁用
│   ├── fixtures/
│   │   ├── fake-provider-scenes.json       # scripted / error / burn 剧情与期望事件序列
│   │   └── snapshots/                      # AgentEvent 流快照（三类剧本 + 确认流）
│   ├── unit/
│   │   ├── shared/  graph/  llm/  tools/  context/  prompts/  providers/  mcp/  session/
│   └── e2e/cli/                            # chat 冒烟三剧本 / resume 续聊 / 断点续跑 / MCP attach
├── scripts/
│   ├── spike_langgraph_api.py              # T01 实证脚本（见 T01 验收清单）
│   └── fake-provider-scenes.py             # 剧情对齐脚本
└── .github/workflows/ci.yaml               # macos-latest + windows-latest
```

依赖方向（B3-12 修订）：`cli → host → core → shared`；`shared` 零框架依赖；`core` 不感知 CLI 与 host。

---

## 4. 数据结构和接口（类图）

```mermaid
classDiagram
    direction LR

    %% ===== shared：协议（零框架依赖） =====
    class AgentEvent {
        <<pydantic CamelModel>>
        +type: Literal[11 类]
        +turn: int?
        +text: str?
        +call: ToolCall?
        +result: ToolResult?
        +request: ConfirmRequest?
        +used_pct: float?
        +before_tokens: int?
        +after_tokens: int?
        +usage: UsageSummary?
        +error: AgentError?
    }
    class ToolCall { +id: str  +name: str  +arguments: str }
    class ToolResult { +call_id: str  +ok: bool  +output: str  +error: str? }  %% M1–M2 口径：旧版 meta 字段属 T10（M5）P1 范围，本期有意裁剪，不镜像
    class ConfirmRequest { +id: str  +tool: str  +args: dict  +reason: str }
    class UsageSummary { +input_tokens: int  +output_tokens: int  +cost: float }
    class AgentError { +message: str  +retriable: bool  +fatal: bool }
    class ConfigDirs {
        <<隔离红线实现点>>
        +user_dir() Path  +project_dir(root) Path
        +db_path() Path  +checkpoint_path() Path  +secret_key_path() Path
    }
    AgentEvent *-- ToolCall
    AgentEvent *-- ToolResult
    AgentEvent *-- ConfirmRequest
    AgentEvent *-- UsageSummary
    AgentEvent *-- AgentError

    %% ===== graph =====
    class AgentState {
        <<TypedDict>>
        +messages: list~AnyMessage~ (add_messages reducer)
        +turn: int
        +budget: BudgetState
        +plan: list~ToolPlan~
        +needs_input: bool
        +stop_reason: str
        +stop_note: str
        +stop_error: dict?
        +heals: int
        +todos: list~dict~
        +summary: str
        +summary_upto: int
        +permission: PermissionState  %% 2026-12-08 D-2 新增，随检查点恢复
        +in_flight: InFlightState     %% 2026-12-08 D-1 新增，幂等键
    }
    class PermissionState {
        <<TypedDict, 随检查点恢复>>
        +mode: "plan"|"default"|"yolo"
        +yolo_armed: bool
        +allowlist: list~str~
    }
    class InFlightState {
        <<TypedDict, 幂等键>>
        +llm_call_id: str?
        +llm_settled: bool
        +tool_call_ids: list~str~
    }
    class RunLimits {
        <<dataclass, 闭包注入不入 state>>
        +max_turns: int = 50
        +token_budget: int = 200000
        +cost_budget: float = 5.0
        +heal_retries: int = 2
        +window_tokens: int = 128000
        +session_id: str
        +project_root: Path
    }
    class ReactGraphFactory {
        +build(model, registry, limits, policy, assembler, compressor, checkpointer) CompiledStateGraph
        -nodes: guard llm gate confirm tools compact finish
    }
    class EventBridge {
        +translate(stream: AsyncIterator~StreamPart~, ctx: BridgeContext) AsyncIterator~AgentEvent~
        -on_interrupt(interrupts) list~ConfirmRequest~
        -synthesize_cancel(usage) Iterator~AgentEvent~
        +budget_exhausted: bool
    }
    ReactGraphFactory ..> AgentState : 定义 schema
    EventBridge ..> AgentEvent : 产出
    EventBridge ..> ConfirmRequest : 从 interrupt 合成

    %% ===== runtime =====
    class AgentRunner {
        +config(thread_id) RunnableConfig
        +run(session_id, text, history) AsyncIterator~AgentEvent~
        +resume_pending(session_id) PendingRun?
        +continue_run(session_id, resume: Command) AsyncIterator~AgentEvent~
        +cancel() void
        -hydrate_if_empty(session_id, history) void
    }
    class PendingRun {
        +next_nodes: tuple
        +requests: list~ConfirmRequest~
        +checkpoint_id: str?
    }
    class CheckpointerFactory {
        +create(kind: Literal["memory","sqlite"], path?) BaseCheckpointSaver
    }
    AgentRunner --> ReactGraphFactory : 惰性编译并缓存
    AgentRunner --> CheckpointerFactory
    AgentRunner --> EventBridge : 流经桥接
    AgentRunner ..> Command : resume=...
    AgentRunner *-- PendingRun

    %% ===== llm =====
    class ChatModelFactory {
        +build(cfg: ModelConfig) BaseChatModel
        +from_env(explicit_id?) BaseChatModel
    }
    class FakeChatModel {
        <<BaseChatModel>>
        +mode: Literal[scripted,error,burn]
        +_llm_type: str
        -_agenerate(messages) ChatResult
        -_astream(messages, stop) AsyncIterator~AIMessageChunk~
        +bind_tools(tools, **kw) Runnable
    }
    class ChunkReader {
        <<静态助手>>
        +text_blocks(chunk) list~str~
        +reasoning_blocks(chunk) list~str~
        +usage(chunk) Usage?
    }
    ChatModelFactory ..> FakeChatModel : DELTA_FAKE_PROVIDER 注入
    ChatModelFactory ..> BaseChatModel : ChatAnthropic / ChatOpenAI(base_url)

    %% ===== tools =====
    class AgentTool {
        <<abstract>>
        +name: str  +description: str
        +schema: dict  +danger: ToolDanger
        +execute(args, ctx: ToolContext) ToolResult
    }
    class ToolContext {
        +session_id: str  +project_id: str
        +project_root: Path
        +abort: asyncio.Event
        +todos: list~TodoItem~
    }
    class ToolRegistry {
        -_tools: dict~str, AgentTool~
        -_file_locks: dict~str, asyncio.Lock~
        -_cmd_sem: asyncio.Semaphore
        +register(tool) void
        +register_builtins() void
        +definitions() list~ToolSpec~
        +to_langchain_tools() list~StructuredTool~
        +execute_batch(plans, ctx) list~ToolResult~
    }
    class PermissionPolicy {
        +mode: plan|default|yolo
        +yolo_armed: bool
        +allowlist: set~str~
    }
    class PermissionGateway {
        -_session_allowed: set~str~
        +check(tool, args, ctx) Decision
        +allow_session(tool) void
    }
    class Decision { +action: allow or confirm or deny  +reason: str? }
    class PathSandbox {
        +assert_inside(root, path) Path
        +command_allowlist(cmd) bool
    }
    class BuiltinTool11 {
        <<read_file write_file edit_file list_dir glob_search grep_search run_command run_tests web_fetch todo_write ask_user>>
    }
    AgentTool <|-- BuiltinTool11
    ToolRegistry o-- AgentTool
    ToolRegistry --> PermissionGateway : gate 节点调用
    ToolRegistry --> PathSandbox
    PermissionGateway --> PermissionPolicy
    PermissionGateway ..> Decision : 返回
    ToolRegistry ..> ToolContext : 执行时构造
    ReactGraphFactory --> ToolRegistry : bind_tools + execute_batch

    %% ===== context / prompts =====
    class BudgetPolicy {
        +pct(budget, limits) float
        +exhausted_msg(budget, limits) str
    }
    class ContextCompressor {
        +window_tokens: int  +trigger_pct: float  +target_pct: float  +keep_recent_turns: int
        +maybe_compact(messages, prev_summary, prev_upto) CompactResult
    }
    class TokenEstimator { +estimate_messages(msgs) int }
    class PromptAssembler {
        +assemble(ctx: PromptContext, overrides) SystemPrompt
        -_static_cache: dict~str, str~
    }
    class PromptLayer { <<abstract>> +layer: LayerId  +build(ctx) PromptSection }
    class OverrideResolver { +resolve(project_md, session_md) OverrideSet }
    ContextCompressor --> TokenEstimator
    PromptAssembler o-- PromptLayer : L1–L7
    PromptAssembler --> OverrideResolver
    ReactGraphFactory --> ContextCompressor
    ReactGraphFactory --> PromptAssembler

    %% ===== session / providers / mcp =====
    class AgentService {
        +create(db_path?, provider?) AgentService
        +ensure_project(root) str
        +open_session(project_id, session_id?) SessionHandle
        +send(session_id, text) AsyncIterator~AgentEvent~
        +list_sessions(project_id) list~SessionRow~
        +budget_exhausted: bool
    }
    class SessionStore {
        +create(path) SessionStore
        +append_message / append_usage / append_compaction
        +list_messages(session_id) list~Message~
        +sum_usage(session_id) UsageSummary
    }
    class MigrationRunner { +apply_all() void }
    class ProviderRegistry {
        +list / upsert / remove / set_default / test
        +resolve(id) BaseChatModel
    }
    class KeyStore { +get(id) str  +set(id, key) void }
    class McpAttacher {
        +connect_all(configs) void
        +register_into(registry) int
        +disconnect_all() void
    }
    SessionStore --> MigrationRunner
    AgentService --> SessionStore
    AgentService --> AgentRunner : send/resume
    AgentService --> ChatModelFactory : provider 解析
    AgentService --> McpAttacher : M2 自动装配
    ProviderRegistry --> KeyStore
    ProviderRegistry ..> ChatModelFactory : 构建 ChatModel
    McpAttacher ..> ToolRegistry : mcp__server__tool

    %% ===== cli =====
    class Repl {
        +run(service, handle) void
        -handle_confirm(requests) list~ConfirmResult~
    }
    class ConfirmCard {
        +render_and_wait(req: ConfirmRequest) ConfirmResult
    }
    class StreamRenderer { +handle(ev: AgentEvent) void }
    class HeadlessRunner { +run(service, handle, text, json_output) int }
    Repl --> ConfirmCard
    Repl --> StreamRenderer
    Repl ..> AgentService : 消费事件流
    HeadlessRunner ..> AgentService : 无确认通道 → 自动拒绝
```

---

## 5. 程序调用流程（时序图）

### 5.1 正常 ReAct（scripted 剧本：工具调用一轮 → 最终答案）

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户
    participant CLI as CLI(repl/renderer)
    participant Svc as AgentService
    participant DB as SessionStore
    participant R as AgentRunner
    participant G as CompiledGraph(LangGraph)
    participant BR as EventBridge
    participant N as 节点 guard/llm/gate/tools/compact/finish
    participant M as ChatModel
    participant TR as ToolRegistry

    U->>CLI: 输入任务
    CLI->>Svc: send(session_id, text)
    Svc->>DB: append(user)
    Svc->>R: run(session_id, text, history=[])
    R->>G: astream(input={messages:[Human], turn:0, budget:...}, config={thread_id})
    loop 每轮
        G->>N: guard
        N-->>BR: custom turn=1（内部标记）
        G->>N: llm
        N->>M: bind_tools(lc_tools).astream([System, ...working_set])
        M-->>N: AIMessageChunk×k（text / tool_call_chunks 分片）
        N-->>BR: messages chunk
        BR-->>CLI: text_delta / thinking_delta（逐 token）
        N-->>BR: custom usage(100,20)
        BR->>DB: append_usage
        alt 无 tool_calls
            G->>N: finish
            N-->>BR: usage_summary, done
        else 有 tool_calls
            G->>N: gate
            N-->>BR: custom tool_call_start×N
            BR-->>CLI: tool_call_start
            alt 含 confirm 档
                G->>N: confirm → interrupt（见 5.2）
            end
            G->>N: tools
            N->>TR: execute_batch(plan)（TaskGroup；文件锁；信号量）
            TR-->>N: ToolResult×N（输入顺序）
            N-->>BR: custom tool_result×N
            BR-->>CLI: tool_result
            BR->>DB: flush assistant(tool_calls) + append(tool)
            G->>N: compact（≥80% 才有 compact_start/done）
        end
    end
    BR-->>Svc: done
    Svc-->>CLI: 流结束
    CLI->>DB: flush assistant 文本
```

### 5.2 确认中断与恢复（同进程，default 档 `write_file`）

```mermaid
sequenceDiagram
    autonumber
    participant CLI as CLI(确认卡)
    participant R as AgentRunner
    participant G as CompiledGraph
    participant CK as InMemorySaver
    participant BR as EventBridge
    participant C as confirm 节点
    participant T as tools 节点

    G->>C: 首次执行（plan 含 1 个 confirm）
    C->>G: interrupt({kind, requests:[ConfirmRequest(write_file)]})
    G->>CK: put 检查点（state.plan 已落，next=confirm）
    G-->>BR: updates {"__interrupt__": (Interrupt,)}
    BR-->>CLI: confirm_request(write_file, args, reason)
    BR-->>R: 流结束，返回 PendingRun{requests}
    CLI->>CLI: Rich 卡：a 允许 / e 编辑参数 / n 拒绝
    CLI->>R: continue_run(Command(resume=[ConfirmResult]))
    R->>G: astream(Command(resume=...), 同 config)
    G->>C: 重跑 confirm：interrupt() 直接返回 resume 值
    C-->>G: {plan: action=execute（编辑后参数复验 required）}
    G->>T: tools → write_file 执行（副作用首次且唯一一次）
    T-->>BR: tool_result
    G->>G: compact → guard → llm …（5.1 继续）
```

### 5.3 断点续跑（M2：进程 A 在等待确认时被杀，进程 B `resume`）

```mermaid
sequenceDiagram
    autonumber
    participant A as 进程 A CLI
    participant CK as checkpoints.db<br/>(AsyncSqliteSaver)
    participant B as 进程 B CLI(delta-lg resume)
    participant Svc as AgentService
    participant R as AgentRunner
    participant G as CompiledGraph
    participant DB as agent.db

    A->>G: run → confirm 节点 interrupt
    G->>CK: 落盘（含 plan、turn、budget、messages）
    A--xA: SIGKILL（确认卡未答复）
    B->>Svc: resume(session_id)
    Svc->>DB: get_session / 归属校验
    Svc->>R: resume_pending(session_id)
    R->>G: aget_state(config)
    G-->>R: snapshot.next=(confirm,), tasks[0].interrupts=(Interrupt,)
    R-->>B: PendingRun{requests:[ConfirmRequest]}
    B->>B: 重现确认卡（用户答复）
    B->>R: continue_run(Command(resume=[...]))
    R->>G: astream(Command(resume=...), config)
    G->>G: 重跑 confirm → tools（副作用只发生一次）
    G-->>Svc: 事件流 → 落库 / 渲染
    Note over R,DB: 若 snapshot.next 为空且线程无消息<br/>（新进程 + M1 内存检查点）→ 从 agent.db 加载历史 hydrate 后作为新轮运行
```

---

## Part B：任务分解

## 6. 依赖包列表（uv 管理，根 pyproject 声明 + 各包按需引用）

| 包 | 约束 | 所属 | 里程碑 | 说明 |
|----|------|------|--------|------|
| `python` | `>=3.11` | 全部 | M1 | 框架硬性下限 |
| `langgraph` | `>=1.2.12,<1.3` | core | M1 | `response_schema` 需 ≥1.2.12（可选） |
| `langgraph-checkpoint` | 传递依赖（随 langgraph） | core | M1 | `InMemorySaver` |
| `langgraph-checkpoint-sqlite` | `>=3.1,<3.2` | core | M2 | `AsyncSqliteSaver` |
| `langchain-core` | `>=1.9,<1.10` | core | M1 | `BaseChatModel` / 消息 / `StructuredTool` |
| `langchain` | `>=1.5.2,<1.6` | core | M1 | `init_chat_model`（可选，便于 preset 字符串解析） |
| `langchain-anthropic` | `>=1.9,<1.10` | core | M1 | `ChatAnthropic` |
| `langchain-openai` | `>=1.8,<1.9` | core | M2 | `ChatOpenAI(base_url)`：OpenAI / DeepSeek / Qwen |
| `langchain-mcp-adapters` | `>=0.3.2,<0.4` | core | M2 | 传递引入 `mcp` 官方 SDK |
| `pydantic>=2` | `>=2.7` | shared/core | M1 | 事件 / 配置建模 |
| `aiosqlite` | `>=0.20` | core | M1 | 会话库 |
| `httpx` | `>=0.27` | core | M1 | `web_fetch`、`models test` 连通性探测 |
| `typer` / `rich` | 最新稳定 | cli | M1 | 命令与渲染 |
| `cryptography` / `keyring` | 最新稳定 | core | M2 | Key 加密（K7 口径） |
| `fastapi` | `>=0.115,<0.116` | host | M4 | Web host HTTP 契约（B3-12 解禁；锁 minor） |
| `uvicorn[standard]` | `>=0.34,<0.35` | host | M4 | serve 事件循环托管（B3-12 解禁） |
| dev：`pytest` `pytest-asyncio` `pytest-cov` `ruff` `mypy` | 最新稳定 | 全部 | M1 | 门禁 |
| dev：`respx` | `>=0.21` | 全部 | M2 | `models test` / `web_fetch` 单测拦截（SSE fixture 回放不再需要） |

> 不引入：`textual`（暂缓）、LangSmith、LangGraph Platform。`fastapi`/`uvicorn` 原定 M4 再议，**B3-12 已解禁**（M4 落地，锁 minor 版本）。

## 7. 任务列表（按实现顺序，MVP 细到可执行；M3–M5 粗粒度）

> 任务数说明：本次要求 MVP（M1-LG + M2-LG）细到可执行，故 MVP 拆为 **T01–T08**（M1 五个、M2 三个），每个任务 ≥3 个相关文件、按模块分组；T09–T11 为 M3–M5 粗粒度阶段任务，开工前再分解。相对「≤5 任务」通用上限属有意超出，原因如上。

| Task ID | 任务名 | 里程碑 | 目标 | 涉及文件（相对路径） | 前置依赖 | 验收标准 | 优先级 |
|---------|--------|--------|------|----------------------|----------|----------|--------|
| **T01** | 项目基础设施 + shared 协议层 + **框架 API 实证 spike** | M1 | uv workspace 四包骨架；`AgentEvent` 11 类与旧版逐一相同的 pydantic 模型；`.delta-lg` 隔离路径；退出码契约；CI；用 spike 把本设计标注「需实证」的点逐项钉死 | `pyproject.toml`、`uv.lock`、`packages/{shared,core,cli,host}/pyproject.toml`、`packages/shared/src/delta_agent_langgraph_shared/{__init__,events,types,config,errors}.py`、`.github/workflows/ci.yaml`、`scripts/spike_langgraph_api.py`、`tests/unit/shared/`、`tests/conftest.py` | 无 | ① `uv sync` 通过，`uv run pytest` 全绿；② `AgentEvent.model_dump(by_alias=True)` 快照与旧版 `events.py` 字段一致（含 11 个 type 字面量）；③ 隔离 HOME 夹具下 `ConfigDirs` 只产生 `.delta-lg`，负向断言不创建 `.delta` / `.delta-py`；④ **spike 报告**（`docs/spike-langgraph-api.md`）逐项给出实证结论：(a) `astream(version="v2", stream_mode=["messages","custom","updates"])` 的 StreamPart 形状与 `__interrupt__` 位置；(b) `astream_events(version="v3")` 原始通道载荷形状（messages/custom/input）；(c) `interrupt` 首句 + resume 重跑幂等；(d) `get_stream_writer` 在 async 节点可用；(e) `AIMessageChunk` 文本块 / reasoning 块 / `usage_metadata` 字段形态（Anthropic）；(f) JSON Schema dict 作 `StructuredTool.args_schema` 后 `bind_tools` 四家可接受；(g) `FakeChatModel` 的 `bind_tools` 覆写与 `tool_call_chunks` 累加得到正确 `tool_calls`；(h) 以历史作为 input 的 hydrate 与 `add_messages` id 去重行为；(i) `AsyncSqliteSaver.from_conn_string` 落盘与跨进程 `aget_state` | P0 |
| **T02** | 模型接入层：ChatModel 工厂（Anthropic 单家）+ FakeChatModel + chunk 归一 | M1 | 用 LangChain ChatModel 替代自研 SSE / ToolCall 累积；Fake 以自定义 ChatModel 接入 | `packages/core/src/delta_agent_langgraph_core/llm/{__init__,factory,fake,chunks}.py`、`tests/unit/llm/`、`scripts/fake-provider-scenes.py`、`tests/fixtures/fake-provider-scenes.json` | T01 | ① `ChatModelFactory.build(ModelConfig(anthropic))` 产出 `ChatAnthropic`，`base_url/model/max_tokens` 映射正确（单测，不联网）；② 环境变量链 `ANTHROPIC_API_KEY` / `DELTA_PROVIDER` / `DELTA_FAKE_PROVIDER` 解析顺序对齐旧版 `resolver.py`；③ `FakeChatModel(scripted)`：历史无 tool 消息 → `astream` 产出 `tool_call_chunks` 分片（`read_file(note.txt)` 参数分两半）→ 累加后 `tool_calls[0]` 完整；有 tool 结果 → 文本分片 `E2E_FAKE_DONE…`；`DELTA_FAKE_LONG_REPLY` / `DELTA_FAKE_CHUNK_DELAY_MS` / `DELTA_FAKE_TOOL(_ARGS)` 语义对齐；④ `error` 剧本抛不可重试 `ProviderError`；`burn` 剧本 `usage_metadata` 200k/200k；⑤ 零网络零密钥 | P0 |
| **T03** | 工具体系 + 权限三档 + 路径沙箱 + 并行执行器 | M1 | 11 内置工具、注册表、权限判定（纯函数）、沙箱、互斥与并发上限 | `packages/core/src/delta_agent_langgraph_core/tools/{__init__,base,registry,permissions,sandbox}.py`、`tools/builtin/{__init__,read_file,write_file,edit_file,list_dir,glob_search,grep_search,run_command,run_tests,web_fetch,todo_write,ask_user}.py`、`tests/unit/tools/` | T01（可与 T02 并行） | ① 工具名、参数 schema、输出格式与旧版一致（逐工具快照测试）；② `../`、绝对路径、软链接（含中间目录软链接 + 叶子不存在）全拒绝；复合命令 `;` `&&` `\|` `$(` 反引号不放行，`FOO=bar npm test` / `export A=1; cmd` 放行（N10 口径）；③ 三档：plan 拒 write/exec；default confirm 档需确认、yolo_only 拒；yolo 未武装降级 default、武装后白名单外 `run_command` 仍 confirm；持久白名单不旁路 yolo_only；④ `execute_batch`：同一文件两次写串行（锁键为 resolve 后绝对路径）、不同文件并行、`run_command` 并发 ≤2（用 asyncio 计数器断言峰值）、结果按输入顺序、异常封装 `ok=False` 且不向上传播；⑤ `to_langchain_tools()` 产出 `StructuredTool` 名称/描述/schema 一致 | P0 |
| **T04** | ReAct 状态图 + 预算/压缩 + 提示词 + 事件桥接 | M1 | 把 §2 落成代码：7 节点图、interrupt 确认、custom 事件、EventBridge、内存检查点 | `packages/core/src/delta_agent_langgraph_core/graph/{__init__,state,builder,emit,bridge}.py`、`graph/nodes/{__init__,guard,llm,gate,confirm,tools,compact,finish}.py`、`context/{__init__,budget,compressor,token_est}.py`、`prompts/{__init__,assembler,layers,overrides,mode_prompt}.py`、`tests/unit/graph/`、`tests/unit/context/`、`tests/unit/prompts/`、`tests/fixtures/snapshots/` | T02、T03 | ① **事件流快照**（FakeProvider 三剧本，`InMemorySaver`）：`scripted` = `tool_call_start` → `tool_result` → `text_delta…` → `usage_summary` → `done`；`error` = `error` → `text_delta("上游调用失败，终止")` → `usage_summary` → `done`；`burn` = `budget_warning(used_pct≥1)` → `text_delta(note)` → `usage_summary` → `done`；每个流以 `done` 结尾且仅一个；② **确认流**：default 档 `write_file` → `tool_call_start` → 流暂停（`__interrupt__`）→ `Command(resume=[approved])` → `tool_result(ok=True)`；恢复后 `tool_call_start` **不重复**、文件只写一次（用计数器工具断言）；拒绝 → `tool_result(ok=False, error=rejected_by_user)`；编辑参数后批准且缺 required → `invalid_args`；headless 自动拒绝；`ask_user` 走同一 interrupt 并以 `confirm_request(tool=ask_user)` 呈现；③ 自愈重试：可重试错误且未流出内容帧 → 重试 ≤2 并注入旧版同款提示；已流出内容帧 → 不重试直接 `error`；④ 压缩：窗口 128k、80% 触发、压至 55% 以下、保留 6 轮，`compact_start/done` 事件、`messages` 长度不减、摘要含旧版前缀；⑤ 提示词 L1–L7 + 模式段文本快照与旧版一致，Identity 覆盖抛 `identity_locked`；⑥ 取消：消费方 `CancelledError` → 桥接层合成「运行已被用户取消」终止序列；⑦ 无任何节点在 `interrupt` 之前发射 custom 事件（代码审查项） | P0 |
| **T05** | 会话库 + 运行器（内存检查点 / hydrate / resume 历史）+ CLI `chat/run/resume` + M1 E2E 验收 | M1 | 端到端可用：`delta-lg chat` REPL + 确认卡 + 流式渲染，`run --json` 骨架，`resume` 续聊 | `packages/core/src/delta_agent_langgraph_core/session/{__init__,db,migrations,store,service}.py`、`runtime/{__init__,checkpointer,runner}.py`、`packages/cli/src/delta_agent_langgraph_cli/{__init__,main,runtime,repl,confirm_card,headless}.py`、`ui/renderer.py`、`commands/{__init__,chat,run,resume}.py`、`README.md`、`tests/unit/session/`、`tests/e2e/cli/test_chat_smoke.py`、`tests/e2e/cli/test_resume_history.py` | T04 | ① 五表 + WAL + `PRAGMA user_version` migration + 软删除；DB 序列满足 `assistant(tool_calls) → tool` 配对；② 隔离 HOME + `DELTA_FAKE_PROVIDER=scripted` 下 `delta-lg chat "任务" --json` 报告含 `E2E_FAKE_DONE`、`toolCalls=[read_file]`、`usage` 字段；`error` 剧本退出码 1（骨架期）；③ REPL：流式渲染 + Rich 确认卡（允许/编辑/拒绝）在 default 档触发；④ `resume --list` 列出会话；新进程 `resume <id>` 后续聊，历史从 `agent.db` hydrate 进线程（模型第二次调用能「看到」历史——用 Fake 剧本断言 `_has_tool_result` 分支）；⑤ 预算按会话：同一会话第二次 `send` 预算从 usage 表重建后继续累加；⑥ 配置目录负向断言不触碰 `~/.delta/`、`~/.delta-py/`；⑦ CI macos + windows 双平台绿 | P0 |
| **T06** | （M2）四家 Provider + `models.json` + Key 加密 + `models` 命令 | M2 | 多 Provider 流式；配置与密钥管理 | `llm/factory.py`（扩展 preset：`openai` / `deepseek` / `qwen` 默认 base_url 与模型名，对齐旧版 `providers/registry.py` 预设表）、`providers/{__init__,registry,keystore,resolver}.py`、`cli/commands/models.py`、`cli/main.py`（注册命令）、`tests/unit/providers/`、`tests/e2e/cli/test_models.py` | T05 | ① 四家 preset 构造参数正确（单测：`ChatOpenAI(base_url=…, model=…, api_key=…)`、`ChatAnthropic`）；② `models add/list/remove/default/test` 落 `~/.delta-lg/models.json`（同名同结构旧版）；③ 密文 `enc:v1:<iv>:<tag>:<data>`，`secret.key` 0600，keyring 可用时优先、不可用兜底；④ `models test` 走 httpx 1-token 探测（respx 拦截）；⑤ 四家真实连通手测记录在 README（需密钥，不进 CI）；⑥ `--provider/--model` 覆盖链对齐旧版 | P0 |
| **T07** | （M2）MCP 接入（adapters + 改名桥接）+ `mcp` 命令 + 并行工具完备 | M2 | MCP 工具可见可调、命名 `mcp__<server>__<tool>` | `mcp/{__init__,config,attach}.py`、`cli/commands/mcp.py`、`cli/main.py`、`tools/permissions.py`（未登记工具按 exec）、`session/service.py`（自动装配 MCP）、`tests/unit/mcp/`（FastMCP 进程内/stdio 测试服务器）、`tests/fixtures/mcp_stdio_server.py`、`tests/e2e/cli/test_mcp_smoke.py` | T06 | ① stdio + streamable HTTP 两类 transport 配置可用；② `MultiServerMCPClient` 以常驻会话（`client.session(name)` + `load_mcp_tools(session, server_name=...)`）加载并**改名**为 `mcp__<server>__<tool>`（adapters 默认无前缀、`tool_name_prefix=True` 为 `<server>_<tool>` 单下划线，已核实），改名后 `bind_tools` 与调用链正常（T01 spike 已验）；③ `mcp add/list/remove --transport stdio\|http`，`.delta-lg/mcp.json` 用户级 < 项目级合并；headers 值加密；④ 未登记 MCP 工具在 default 档每次确认、plan 档拒绝、yolo 武装后放行；⑤ `DELTA_FAKE_TOOL=mcp__e2e__echo` E2E 跑通；⑥ 并行：MCP 工具与内置工具同批并行，单服务器故障不阻塞会话启动 | P0 |
| **T08** | （M2）`SqliteSaver` 断点续跑 + `resume` 增强 + 项目级配置 | M2 | 杀进程后从断点续跑，含未决确认 | `runtime/checkpointer.py`（`AsyncSqliteSaver` → `~/.delta-lg/checkpoints.db`）、`runtime/runner.py`（`resume_pending` / `continue_run`）、`session/service.py`（`PendingRun` 暴露）、`cli/commands/resume.py`（`--at <checkpoint>` 占位）、`cli/repl.py`（启动先处理 PendingRun）、`prompts/overrides.py`（项目级 `.delta-lg/agent.md`）、`tests/e2e/cli/test_resume_checkpoint.py`、`tests/unit/runtime/` | T07 | ① 子进程运行至确认卡（`DELTA_FAKE_CHUNK_DELAY_MS` 放宽时序）→ SIGKILL → 新进程 `delta-lg resume <id>` **先重现 `confirm_request`** → 答复后继续并完成，副作用工具计数 == 1；② 在 `tools` 节点执行中杀进程 → `resume` 从 `tools` 重跑（副作用重跑为已知语义，README 明示，R2 边界）；③ `checkpoints.db` 与 `agent.db` 分文件，WAL；④ `resume --permission plan` 以恢复时策略为准（N6）；⑤ 项目级 `agent.md` 覆盖 L3 Project 层，Identity 不可覆盖；⑥ `aget_state` 可读当前消息与 `next`（US-L04） | P0 |
| **T09** | （M3，粗粒度）headless 完整协议 + `run --json` + Plan-Execute 子图 + Multi-Agent 子图 **（已分解为 T09-1～T09-5，见 `docs/tasks-t09-m3.md`）** | M3 | 退出码 0–5 全语义；两种模式以子图实现，子图事件透传（`subgraphs=True` / v3 `stream.subgraphs`）；**已裁决偏离（2026-12-08）**：① 调度采用 LangGraph `Send` 原生并行（按拓扑层派发），有意偏离旧版 Worker Pool claim/租约/心跳，tasks 表降级为产品记录（状态机校验保留）；② `AgentEvent` 新增可选字段 `agent`（缺省 None，主图事件恒 None），用于子 Agent 事件标识，Q3 的 11 类 type 不变；③ headless JSON 报告对齐旧版字段 {status,result,errorCode,toolCalls} 并保留 exitCode 兼容 | `cli/headless.py`、`graph/modes/{plan_execute,multi_agent}.py`、`graph/bridge.py`（子图命名空间 → agent 标识）、`session/tasks.py` | T08 | `--mode` 三模式可用；子 Agent 事件带标识；退出码 0–5 全覆盖；MVP 的 `confirm`/`tools` 节点在并行分支下不写同一 state 通道 | P1 |
| **T10** | （M4，粗粒度）Web host（`serve --port 8108`）+ 记忆 + Skills + 检索 + `replay` **（开工前分解；Q7 已拍板：复用 TS 版 Vue 构建产物，后端与 TS 版 HTTP/SSE 契约线级兼容）** | M4 | HTTP + SSE；`POST /confirm` 走 `Command(resume=...)` | `packages/host/src/.../{app,sse,static}.py`、`memory/*`、`skills/*`、`session/search.py`、`cli/commands/replay.py` | T09 | Web 端可发消息、看流、确认；**前端 = TS 版 Vue 构建产物原样对接（Q7 用户拍板 2026-12-09）**，后端接口契约以 TS 版源码核实为准；F20–F23 口径对齐旧版 | P1 |
| **T11** | （M5，粗粒度）时间旅行调试 + 检查点治理 + Studio 接入 | M5 | `replay --checkpoints`、`resume --at <checkpoint>` 分叉（`get_state_history` + `update_state` + `checkpoint_id` 重放，分叉生成新会话）；检查点保留策略 | `cli/commands/replay.py`、`runtime/history.py`、`runtime/checkpointer.py`（清理） | T10 | 分叉重跑不影响原会话；检查点清理命令可用 | P2 |

---

## 8. 共享知识（跨文件 / 跨任务约定与红线）

1. **事件协议红线**：`AgentEvent` 的 11 个 `type` 与字段语义与旧版 `packages/shared/src/delta_agent_shared/events.py` 逐一相同；序列化 `model_dump(by_alias=True)`（camelCase）；**禁止私加事件类型**，新增先回写本文档 §2.6。桥接层内部标记（如 `{"type":"turn"}`）只在 `custom` 通道内流转，**不得**泄漏为 AgentEvent。**（B3-12 补充）core `AgentEvent` → TS 线上 `HubEvent` 的 16 项字段差异（A0.5 表）整形收敛于 `host/wire.py` 单点（与桥接层同纪律），`shared/events.py` 不动。**
2. **事件顺序契约**：`tool_call_start×N → confirm_request×k → tool_result×N`；每个流以唯一 `done` 结尾；终止序列按 §2.6 表尾。
3. **interrupt 红线（R2）**：只有 `confirm` 节点调用 `interrupt()`，且 `interrupt()` 之前必须**零副作用、零 custom 事件**（构造 interrupt 载荷所需的纯读 state 计算允许前置，resume 重跑幂等）；工具副作用只存在于 `tools` 节点与工具 `execute` 内；不在 `try/except` 中包裹 `interrupt()`；不在循环内调用 `interrupt()`；并行节点不得各自 interrupt。
4. **state 纪律**：`AgentState` 全部通道可序列化；只有 `messages` 用 `add_messages`，其余 LastValue；同一 super-step 只允许一个节点写同一通道；运行时对象（模型、锁、`ToolContext`、策略）经闭包注入，不入 state。
5. **配置目录隔离红线**：所有路径经 `shared/config.py::ConfigDirs`；仅读写 `~/.delta-lg/` 与 `<root>/.delta-lg/`；**禁止**读写 `~/.delta/`、`.delta/`、`~/.delta-py/`、`.delta-py/`；业务代码禁止硬编码目录名；测试以隔离 HOME/USERPROFILE 夹具 + 负向断言守护。
6. **环境变量**：`DELTA_FAKE_PROVIDER=scripted|error|burn` 及 aux `DELTA_FAKE_TOOL / DELTA_FAKE_TOOL_ARGS / DELTA_FAKE_LONG_REPLY / DELTA_FAKE_CHUNK_DELAY_MS`、`DELTA_PROVIDER`、`DELTA_MODEL`、四家 `*_API_KEY`：名称与语义全部沿用旧版（Q6 推荐）。
7. **工具红线**：工具失败不抛出中断主循环，封装为 `ToolResult(ok=False)` 回喂；工具名与旧版逐一相同；MCP 工具名 `mcp__<server>__<tool>`；未登记工具按 exec 档；路径沙箱 resolve 后校验、根目录不存在 fail-closed；写互斥锁键取 resolve 后绝对路径。
8. **core 禁 print / 禁 stdio**：core 内任何模块不得 `print`、不得读写 stdin/stdout；日志走 `logging`（stderr）；唯一 `asyncio.run()` 在 CLI 入口。**（B3-12 补充 uvicorn 事件循环口径）**serve 进程不再显式 `asyncio.run`——事件循环由 `uvicorn.run` 托管；aiosqlite 连接必须绑定该循环，故 host 依赖经 `deps_factory` 在 lifespan 内惰性装配（`app.py::default_deps_factory`），测试可用同步直注 `deps=` 绕过 lifespan。
9. **存储约定**：WAL；`PRAGMA user_version` migration；软删除 `deleted_at`；原始消息永不删除（压缩只写 `summary` 与 compactions 记录）；业务库与检查点库分文件。
10. **框架使用边界**：只用 LangGraph 低阶原语（`StateGraph` / `interrupt` / `Command` / `get_stream_writer` / checkpointer）与 `langchain-core` ChatModel；不引入 `create_agent`、中间件、LangSmith；所有框架流 API 调用集中在 `graph/bridge.py`，其余模块不得直接消费 StreamPart。
11. **命名**：模块 `delta_agent_langgraph_*`；CLI `delta-lg`；serve 端口 8108；变量 snake_case；事件 type 为 snake_case 字面量。
12. **测试约定**：单测以 FakeChatModel / 假工具为主，零网络；E2E 以 `DELTA_FAKE_PROVIDER` + 隔离 HOME；事件流快照存 `tests/fixtures/snapshots/`；CI macos + windows。
13. **文档约定**：每个新模块文档头须标注「本模块的 X 指的是…不是…」锚点；有意偏离旧版口径处必须显式标注「有意偏离」并说明（本文已标：D4 压缩投影、K6 自研 tools 节点；**2026-12-08 D-3 移除 `ask_user` 复用 `confirm_request`——该项已回退旧版口径，不再是偏离项**）。

---

## 9. 决策点（2026-12-08 已回写用户拍板结果）

> 状态：原「待拍板」条目已由用户拍板并回写。Q1 / Q3 / Q4 采纳架构推荐；Q5 用户改选内置摘要；N6（权限）/ N7（幂等键）/ N11（ask_user）按 §9.2 决策落实。未单独提问的 K 项按原推荐执行。

### 9.1 对 PRD Q1–Q10 的架构侧推荐（含用户最终决策）

| # | 问题 | 架构推荐 | 用户最终决策（2026-12-08） | 理由 / 备注 |
|---|------|----------|---------------------------|-------------|
| Q1 | MVP 范围 | **M1-LG + M2-LG**（同意 PRD） | ✅ **已采纳**：M1-LG + M2-LG | T01–T08 覆盖；M1 先内存检查点打通链路，M2 换 SqliteSaver |
| Q2 | CLI 名 / 包名 | `delta-lg`；PyPI `delta-agent-langgraph`；**模块 `delta_agent_langgraph_{shared,core,cli,host}`** | 未提问，按推荐执行 | 见 K9 / N2 |
| Q3 | 事件协议与命令行一致 | **一致**；原拟新增两条协议内约定：① `confirm_request` 对 `ask_user` 复用；② 并行多确认连续发 k 条 `confirm_request`（②保留） | ✅ **采纳一致**；⚠️ **约定①删除**——`ask_user` 恢复旧版报错口径，不复用 `confirm_request`（见 N11 / D-3）。约定②保留 | 用户拍板严格一致，11 类事件语义不变；`ask_user` 改动会破坏 G3，故回退旧版 |
| Q4 | 检查点存储 | **SQLite 分文件** `~/.delta-lg/checkpoints.db`（同意 PRD） | ✅ **已采纳**：SQLite 分文件 | `AsyncSqliteSaver`（3.1.3）；分文件避免与业务 migration 互扰；M1 内存 |
| Q5 | 压缩实现 | **自研节点**（同意 PRD a）；实现改为「摘要 + 覆盖索引」投影，`messages` 不删 | ⚠️ **用户改选：LangChain 内置摘要**（非推荐） | 须补阈值映射（80%/55%/6 轮）与 `compact_*` 载荷对齐；产物仍落 `summary + summary_upto` 兼容 D4；T01 spike 增补可配置性实证，不达标则回退自研节点 |
| Q6 | Fake 变量名 | **沿用 `DELTA_FAKE_PROVIDER`**（同意 PRD） | 未提问，按推荐执行 | 环境变量为进程级，三版并存互不影响；aux 变量一并沿用 |
| Q7 | Web 前端（M4） | **已拍板（用户 2026-12-09）**：复用 TS 版 Vue 构建产物原样对接 | Q7 落点（B3-12 回写）：host 只实现 TS 版 HTTP/SSE 契约（A0.3 清单），前端 dist 零改动托管（`StaticHost`），后端接口契约以 TS 版源码核实为准 | 后端只暴露 HTTP + SSE + `POST /confirm`（内部即 `Command(resume=...)`），前端形态不影响 core |
| Q8 | MCP 接入 | **`langchain-mcp-adapters`**（同意 PRD），但须自写改名桥接 + 常驻会话 | 未提问，按推荐执行 | 已核实：adapters 默认**无前缀**，`tool_name_prefix=True` 生成 `<server>_<tool>`（单下划线），与 `mcp__<server>__<tool>` 不符 → `attach.py` 用 `StructuredTool.model_copy(update={"name": ...})` 改名；默认 `get_tools()` 每次调用新建会话（无状态），与旧版常驻连接不同 → 用 `client.session(name)` 上下文常驻 |
| Q9 | Python 版本 | **≥ 3.11**（被框架硬性要求坐实） | 未提问，按推荐执行 | `langchain*` 系 requires-python ≥ 3.11 |
| Q10 | 三版关系 | 三版并存、各自演进（同意 PRD） | 未提问，按推荐执行 | 本设计无任何跨版读写 |

### 9.2 架构侧新发现的事项（含用户决策）

| # | 事项 | 结论 / 假设（2026-12-08 更新） |
|---|------|-------------|
| N1 | **框架版本锁定策略** | `uv.lock` 提交入库；约束锁 minor（`langgraph >=1.2.12,<1.3` 等，§1.2）；升级框架作为独立任务（跑全套事件快照）；`response_schema`（≥1.2.12）暂不使用 |
| N2 | **模块命名** | `delta_agent_langgraph_shared` 等全名（K9）。备选缩写 `delta_agent_lg_*` 更短但可读性差；若用户坚持 PRD 原文「包名 `delta_agent_langgraph`」也可改为单包多子模块（`delta_agent_langgraph/{shared,core,cli}`），但会失去 CLI 不依赖框架的分层 |
| N3 | **流式 API：v2 StreamPart 为主、v3 事件流为升级路径**（K2） | v3 自 1.2 引入、文档对原始通道载荷形状描述尚薄；T01 spike 双路实证后再定 M2 是否切换 |
| N4 | **确认中断粒度**：单 interrupt 携带列表（K3） | 若用户偏好「逐张独立 interrupt」（每张卡一次 resume），需改为 `confirm` 节点内多次 `interrupt()`，恢复轮次 = 卡数，且须遵守按索引重放规则；不推荐 |
| N5 | **业务库 / 检查点双真相**（K8、§2.8） | 产品真相 = `agent.db`；运行态 = 检查点；hydrate 规则与预算重建如 §2.5；接受「事件已流出但落库未提交」窗口（与旧版一致） |
| N6 | **恢复时的权限策略 / 模型 / 预算上限** | ✅ **已决策（D-2）**：权限状态入 `AgentState.permission` 随检查点恢复，**不再以 resume 参数为准**；模型 / 预算上限仍以 CLI 参数为准（原口径不变）。对应 §2.2 新增 `PermissionState`，§2.2 `RunLimits` 移除 `PermissionPolicy` |
| N7 | **模型调用中断的重复扣费** | ✅ **已决策（D-1）**：**引入在途调用标记 / 幂等键**，`llm` / `tools` 节点消费前先做幂等判定，严格满足 PRD R2（不得重复写文件 / 重复扣费），**不放宽口径、不仅文档明示**。原「进程在 llm 节点中途被杀 → 恢复重调模型重复计费一次」的问题由 `AgentState.in_flight` 解决（见 §2.2）：`llm_call_id` + `llm_settled` 查 usage 表避免重调；`tool_call_ids` 查 ToolResult 表避免重跑副作用。T08 验收须增加「重复扣费零次、重复副作用零次」断言；M5 不再需要评估「在途调用标记」（已提前到 MVP） |
| N8 | **自愈重试位置** | 在 `llm` 节点内实现（不建 retry 边，避免额外检查点与事件重放）；ChatModel `max_retries` 仅用于连接层错误（默认值 T01 spike 实证） |
| N9 | **`tool_call_start` 发射点在 `gate`** | 保证与旧版顺序一致且不因 resume 重跑；副作用是 denied/unknown 调用也会先发 `tool_call_start`（与旧版一致） |
| N10 | **`todo_write` 写回 state 的方式** | tools 节点特例：执行后把 `ToolContext.todos` 回写 `state.todos`；不使用 `Command(update=...)`（增加复杂度且与自研节点不符） |
| N11 | **headless 下 `ask_user`** | ✅ **已决策（D-3）：恢复旧版口径**——headless 无提问通道时 `ask_user` 报错 `fail`，**不再自动回答**；`ask_user` 不复用 `confirm_request` 事件，避免破坏 G3「11 类事件语义不变」。仅高危确认走 `confirm` 节点 interrupt + headless 自动拒绝（fail-safe）。§2.6 事件映射与 T04 验收相应调整 |
| N12 | **Windows 支持优先级** | 与旧版 N6 同：macOS 为主验收、Windows 为 CI 门禁 |
| N13 | **LangChain 消息与旧版 `Message` 的落库映射** | 业务库 `messages` 表沿用旧版 `Message{role,content,tool_calls,tool_call_id}` 形态；桥接层/服务层做 `AnyMessage ↔ Message` 映射；`AIMessage` 的 reasoning 块**不入库**（旧版无此字段） |

---

## 10. 风险与应对

| 风险 | 说明 | 应对 |
|------|------|------|
| R1 框架版本迭代快 | 1.x 中间件体系、1.1 v2 流格式、1.2 事件流 API 变动频繁 | 锁 minor + `uv.lock`；只用低阶 API；框架流消费集中在 `bridge.py`；T01 spike 把「需实证」项钉死；升级框架 = 独立任务跑全套事件快照 |
| R2 interrupt 重跑语义 | resume 时节点从头重跑，interrupt 之前的副作用重复 | ✅ **已决策并落实**：§2.4 结构保证（`confirm` 节点 interrupt 首句、之前零工作；`gate`/`tools` 无 interrupt；custom 事件只在无 interrupt 节点发射；T04 验收 ⑦ 代码审查 + 计数器断言）；N7 的「llm/tools 节点中途被杀重跑」由 `AgentState.in_flight` 幂等键解决（D-1），T08 增加「重复扣费零次 / 重复副作用零次」断言，不再仅文档明示 |
| R3 事件映射完整性 | 框架流与 11 类事件非一一对应 | §2.6 逐项映射表 + 终止序列表；快照测试三剧本 + 确认流；桥接层单点维护 |
| R4 并行工具策略落地 | 互斥 / 并发上限 / 错误码注入 | 结论：自研 tools 节点（K6），理由有源码依据；框架 `ToolNode` 仅作备选 |
| R5 三版并存混淆 | `~/.delta/`、`~/.delta-py/`、`~/.delta-lg/` 同机 | `ConfigDirs` 单一来源 + 负向断言测试；README 人工迁移指引（models.json / mcp.json 同结构可复制） |
| R6 行为对齐成本 | 以 §4 矩阵「保留 / 语义保留」为验收边界 | 事件流快照 + 工具输出快照 + 提示词快照三件套做对齐；不承诺旧版 P1 批次 |
| R7（新）`astream_events(v3)` 较新 | 文档对原始通道载荷形状描述不全 | 主路 v2 StreamPart；v3 作升级路径；桥接层隔离 |
| R8（新）并行工具中 interrupt 取消兄弟 | 已核实：并行节点首个 `GraphInterrupt` 取消兄弟协程；`ToolNode` 默认只捕获 `ToolInvocationError` 且 gather 无 `return_exceptions` | interrupt 不放并行节点；不用 `ToolNode` 执行；自研节点内单工具异常全捕获 |
| R9（新）`FakeChatModel` 的 `bind_tools` 与分片累加 | `BaseChatModel.bind_tools` 未实现会抛 `NotImplementedError`；`tool_call_chunks` 累加依赖 chunk 的 `id/name/index` 字段正确 | T02 实现 `bind_tools` 返回 self；T01 spike (g) 先验 |
| R10（新）Anthropic thinking 块形态 | `langchain-anthropic` 1.9 下 reasoning 在 chunk 中的字段（`content_blocks` / `additional_kwargs`）需实证 | T01 spike (e)；`llm/chunks.py` 归一读取；无 thinking 的 Provider 不发 `thinking_delta` |
| R11（新）hydrate 与 `add_messages` id 去重 | 以业务库历史作为 input 时的消息 id 行为 | T01 spike (h)；必要时在 hydrate 时显式赋稳定 id（`uuid7`/序号） |
| R12（新）检查点体积无界增长 | 长会话每节点一检查点 | MVP 不处理；T11 治理（PRD P2-03）；M2 记录单会话检查点数量作为观测指标 |
| R13（新）MCP adapters 无状态会话 | 默认每次工具调用新建会话，stdio 服务器会反复拉起子进程 | `attach.py` 用常驻 `client.session(name)`；T07 E2E 断言子进程只拉起一次 |
| R14（决策回写）Q5 用户改选 LangChain 内置摘要 | 内置摘要会调用模型，阈值 / 保留规则与旧版 80%/55%/6 轮不同，且可能改变 `compact_*` 事件载荷 → 破坏事件快照对齐与预算可预测性 | ① T01 spike 实证阈值与载荷可配置性；② 显式映射旧版阈值；③ 摘要产物落 `summary + summary_upto` 兼容 D4；④ 不达标则回退自研 `compact` 节点（原推荐）。升级为 T01 完成门禁 |

---

## 附：任务依赖图

```mermaid
graph TD
    T01[T01 基础设施+shared+spike] --> T02[T02 ChatModel 工厂+FakeChatModel]
    T01 --> T03[T03 工具+权限+沙箱+并行执行器]
    T02 --> T04[T04 ReAct 状态图+预算/压缩+提示词+事件桥接]
    T03 --> T04
    T04 --> T05[T05 会话库+运行器+CLI chat/run/resume+M1 E2E]
    T05 --> T06[T06 M2: 四家 Provider+models.json+Key]
    T06 --> T07[T07 M2: MCP 接入+mcp 命令+并行完备]
    T07 --> T08[T08 M2: SqliteSaver 断点续跑+项目级配置]
    T08 --> T09[T09 M3: headless 协议+Plan-Execute/Multi-Agent 子图]
    T09 --> T10[T10 M4: Web host+记忆/Skills/检索/replay]
    T10 --> T11[T11 M5: 时间旅行+检查点治理+Studio]
```
