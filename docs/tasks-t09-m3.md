# T09（M3）任务分解：headless 完整协议 + `run --json` + Plan-Execute / Multi-Agent 子图

> 版本：v1.0 ｜ 日期：2026-12-08 ｜ 作者：架构师
> 上游输入：`docs/design-langgraph-rewrite.md` §9 T09 行、`docs/prd-langgraph-rewrite.md`（US-L06 / P1-01/02/03/10 / F16/F17/F18）、`docs/spike-langgraph-api.md`、`docs/event-snapshot-baseline.md`
> 退出码语义核实来源：旧版源码 `~/work/project/delta-agent-python/packages/cli/src/delta_agent_cli/headless.py`（逐行核实，非猜测）；两模式行为口径：旧版 `engine/{plan_execute,multi_agent,planning}.py`、`session/tasks.py`
> 现状基线：MVP（T01–T08 + T12/T13/T14）已交付，274 passed / ruff 全绿
> 状态：待主理人确认 4 项待明确事项（见 §A5 / §B4）

---

## Part A：实现方案

## A1. 实现方案 + 框架选型

### A1.1 核心难点与对策

| # | 难点 | 对策 |
|---|------|------|
| M1 | 并行分支下的 state 通道冲突 | LangGraph 同一 super-step 多分支写同一 LastValue 通道会抛 `InvalidUpdateError`。方案：**并行 worker 只允许写一个带 reducer 的通道 `node_results`（`operator.add`）**；MVP ReAct 图以「注册子图 + input/output schema 过滤」方式接入，其内部 `plan/needs_input/todos/turn/…` 通道写入全部留在子图自己的检查点命名空间内，**不回写父图**——这是验收项「confirm/tools 在并行分支下不写同一 state 通道」的实现机制（详见 A1.4 通道纪律表） |
| M2 | 子图事件透传 + agent 标识 | v2 `astream(..., subgraphs=True)` 的 StreamPart 自带 `ns`（子图命名空间路径，root 为空元组）。桥接层新增：① worker 内发出一次内部标记 `{"type":"agent_bind","agent":…}`（guard 节点读 `state["agent"]`），桥接按 `part.ns → agent` 建映射；② 所有带非空 ns 的 AgentEvent 补 `agent` 字段；③ 模式图下**抑制子图级 `done` / `usage_summary`**（ns 非空），由模式 finish 节点聚合发出唯一终止序列（对齐旧版「节点级 done/usage_summary 抑制、聚合后统一发出」） |
| M3 | `AgentEvent` 需要 agent 标识但 Q3 禁止私加事件类型 | Q3 锁的是 **11 类 type**，未锁字段集。方案：新增**可选字段** `agent: str \| None = None`（camel 别名 `agent`，缺省 None），主图事件恒为 None → 序列化结果与 M1/M2 完全兼容；快照比对脚本按 A5-1 口径升级后重审基线（比对脚本当前对字段集做严格 diff，新增字段会导致 `--compare` 失败，必须同步升级） |
| M4 | 退出码 0–5 全语义 | 已从旧版源码逐行核实（headless.py L92–137 + shared/errors.py L58–64），完整判定表见 A1.3。新版现状有 3 处偏差需修正：`error` 事件非轮次上限时现状返回 1（应为 2）；无 KeyboardInterrupt → 5；JSON 报告字段与旧版不一致 |
| M5 | 两种模式的编排调度 | 旧版用进程内 Worker Pool 竞争领取 tasks 表节点（claim/租约/心跳）。M3 改用 **LangGraph `Send` 原生并行**：dispatch 节点按拓扑层逐层 `Send(worker, WorkerInput)` 派发，依赖门控天然由「层间串行」实现。**有意偏离旧版调度机制**（不复刻 claim/lease/heartbeat）；tasks 表降级为**产品记录**（节点状态/result 落库供检查者审阅与后续 replay）。需回写设计文档（见 A5-3） |
| M6 | Send 分支内 interrupt 的恢复 | worker 子图内 confirm 节点 interrupt 会传播为父图 `__interrupt__`（带 ns）。headless 自动拒绝、CLI 确认卡的 `Command(resume=[...])` 是否直达子图 interrupt，**旧 spike 未覆盖** → T09-1 先实证（spike (l)）；若证伪则启用预案：wrapper 节点内 `ainvoke` 子图 + 手动向父 custom 通道重发事件（外部契约不变） |

### A1.2 组合方式：复用 vs 新建

| 组件 | 处置 | 说明 |
|------|------|------|
| 七节点 ReAct 图（guard/llm/gate/confirm/tools/compact/finish） | **完全复用** | `build_react_graph(...)` 编译产物直接作为模式图的 worker 子图节点（`add_node("worker", react_compiled, input=WorkerInput, output=WorkerOutput)`）；不复制、不改边。唯一改动：`AgentState` 增加 `agent` 通道（仅运行输入写入，无节点写它，不破坏红线），guard 节点开头补发一次 `agent_bind` 内部标记 |
| Planner / 编排器 / 检查者 | **新建节点** | 独立 LLM 调用（无 tools），流式文本以 AgentEvent（text_delta/thinking_delta）经 custom 通道发出；输出 JSON 解析平移旧版 `planning.py` 的 `parse_plan_json` / `build_plan_nodes` / `topo_layers`（宽松提取 + 序号依赖解析 + 回退单节点 + Kahn 环检测），文案逐字对齐 |
| 模式图骨架 | **新建** | `graph/modes/{state,planning,plan_execute,multi_agent,factory}.py`；自有 `ModeState` schema；与 MVP 图通过 input/output schema 隔离 |
| tasks 持久化 | **新建（平移简化）** | `session/tasks.py` + migration v3 `tasks` 表（对齐旧版列结构）；保留 create/get/list_nodes/transition（状态机校验）/cancel_blocked；**不复刻** claim/租约/心跳/孤儿回收（Send 模型不需要，A5-3） |
| EventBridge | **修改** | ns→agent 映射 + agent_bind 消费 + 模式图下子图终止事件抑制；其余映射逻辑不动 |
| headless | **重写** | 完整退出码 0–5 + 旧版 JSON 报告字段（A1.3/A1.5） |

### A1.3 退出码 0–5 全语义表（旧版源码核实口径）

来源：旧版 `delta_agent_cli/headless.py`（KeyboardInterrupt L92–98、编排异常 L99–106、budget 优先判定 L122–125、failed 内 max_turns/engine_fatal 二分 L126–132）+ 旧版 `delta_agent_shared/errors.py`（EXIT_OK=0 … EXIT_INTERRUPTED=5）。

| 码 | 常量 | status | errorCode | 触发条件（判定顺序即优先级） | 新版落点 |
|----|------|--------|-----------|------------------------------|----------|
| 5 | `EXIT_INTERRUPTED` | `interrupted` | `interrupted` | `KeyboardInterrupt`/SIGINT；**仍输出 JSON 报告后退出** | 新增 try/except KeyboardInterrupt |
| 1 | `EXIT_GENERIC_ERROR` | `failed` | `generic_error` | 命令层编排异常：Provider 解析失败、会话不存在、`service.send` 抛异常等（`except Exception` 兜底） | 已有雏形，保留 |
| 4 | `EXIT_BUDGET_EXHAUSTED` | `budget_exhausted` | `budget_exhausted` | 流中出现过 `budget_warning(used_pct ≥ 1.0)`（即 `service.budget_exhausted`）；**优先级高于 failed 判定**（旧版 L122 先判 budget） | 已有，调整优先级顺序 |
| 3 | `EXIT_MAX_TURNS` | `failed` | `max_turns` | 流中出现 `error` 事件且 message 含**判定契约文案「已达最大轮次上限」** | 已有（现状正确） |
| 2 | `EXIT_ENGINE_FATAL` | `failed` | `engine_fatal` | 流中出现 `error` 事件且非轮次上限（`stop_reason=provider_error`、计划环检测、节点执行失败等） | **修正**：现状误返回 1 |
| 0 | `EXIT_OK` | `completed` | （空） | 事件流正常收尾（`done`），无 error、预算未耗尽 | 已有 |

> 判定实现为顺序短路：KeyboardInterrupt(5) / 异常(1) 在 try 内直接返回；流结束后 4 > (3 | 2) > 0。**退出码判定不依赖 mode**：模式图收口发出的 `error`（环检测/节点失败）同样落到 2，轮次上限文案落到 3——T09-5 用「模式 × 退出码」矩阵回归。

### A1.4 并行分支 state 通道纪律（验收重点）

模式图父级 `ModeState` 通道与唯一写者：

| 通道 | reducer | 唯一写者 | 说明 |
|------|---------|----------|------|
| `messages` | `add_messages` | 模式级节点（planner/checker/finish 追加 assistant 文本） | 与 MVP 图同名通道，但 worker 不经 output schema 回写父 `messages` |
| `input_text` | LastValue | 仅运行输入 | 整体任务文本 |
| `plan_items` | LastValue | 仅 `dispatch` | 解析后的节点清单（含依赖、agent 标签） |
| `node_results` | **`operator.add`** | **仅 worker（并行分支）** | 每个分支返回 `{"node_results": [NodeOutcome]}`，reducer 合并 → **并行分支唯一的父级写通道，无冲突** |
| `layer` / `pending` | LastValue | 仅 `dispatch` / `collect` | 层间推进游标 |
| `verdict` / `rework_rounds` | LastValue | 仅 `checker` | 检查者闭环 |
| `usage_totals` | LastValue | 仅 `finish` | 从 `node_results[].usage_delta` 求和（BridgeContext 的 usage 累计仍照常工作，用于预算耗尽判定与取消合成） |
| `stop_reason` / `stop_note` | LastValue | 仅 `dispatch`（环检测）/ `collect`（节点失败） | 复用 MVP 语义的文案：`计划存在循环依赖，无法执行`、`存在执行失败的节点，已取消下游依赖` |

worker 子图（MVP ReAct 图）：

- `WorkerInput`（input schema）：`messages`（单条 Human 节点任务）、`turn=0`、`budget`、`permission`、`in_flight`、`todos`、`summary*`、`heals`、**`agent`（agent 标签）**；
- `WorkerOutput`（output schema）：仅 `node_results`（单元素列表）；
- worker 内部 confirm/tools 对 `plan/needs_input/todos/…` 的写入**全部留在子图检查点命名空间**（共享同一 checkpointer，ns = worker 命名空间），经 output schema 过滤后**只有 `node_results` 到达父图** → 并行分支下 confirm/tools 不写父级任何 LastValue 通道。

agent 标签格式（对齐旧版 worker_prefix 口径）：`plan-execute:{seq}` / `multi-agent:{seq}`（seq 为节点在计划中的 1-based 序号；旧版 worker id 为 `plan-execute:0..n`，取 1-based 以与事件 turn 语义区分，属展示口径，不涉协议）。

### A1.5 headless JSON 报告（对齐旧版完整协议）

```json
{
  "status": "completed|failed|budget_exhausted|interrupted",
  "sessionId": "sess_...",
  "result": "<text_delta 聚合文本>",
  "toolCalls": [{"id": "call-1", "name": "read_file"}],
  "usage": {"inputTokens": 100, "outputTokens": 20, "cost": 0.0},
  "errorCode": "generic_error|engine_fatal|max_turns|budget_exhausted|interrupted|",
  "exitCode": 0
}
```

- `toolCalls` 形态对齐旧版 `{id, name}`（现状为 `{name, arguments}`，**修正**）；
- 保留 `exitCode` 额外字段便于脚本消费（旧版无、新增不破坏旧口径；见 A5-2）；
- M1 骨架期字段 `output` / `error` 由 `result` / `errorCode` 取代；
- `chat <任务>`（无 `--json`）走 renderer 流式渲染 + 退出码（现状误输出 JSON，**修正**）；
- headless fail-safe 自动拒绝（含 worker 子图 interrupt）保留，`ask_user` 维持 D-3 fail 口径。

---

## A2. 文件列表（相对路径，【新增】/【修改】）

```
packages/shared/src/delta_agent_langgraph_shared/
├── events.py                    【修改】AgentEvent 增可选字段 agent（None 缺省）
└── errors.py                    【修改】退出码 0–5 注释更新为落地口径（去「占位」表述）

packages/core/src/delta_agent_langgraph_core/
├── graph/
│   ├── state.py                 【修改】AgentState 增 agent 通道（仅运行输入写入）+ initial_state 参数
│   ├── builder.py               【修改】透传 agent；无结构变更
│   ├── bridge.py                【修改】ns→agent 映射、agent_bind 消费、模式图子图 done/usage_summary 抑制
│   ├── nodes/guard.py           【修改】开头补发 agent_bind 内部标记（agent 非空时）
│   └── modes/                   【新增】
│       ├── __init__.py          【新增】
│       ├── state.py             【新增】ModeState / WorkerInput / WorkerOutput / NodeOutcome / 通道纪律
│       ├── planning.py          【新增】PLANNER_INSTRUCTION / CHECKER_INSTRUCTION / parse_plan_json /
│       │                                  build_plan_items / topo_layers / verdict_of（平移旧版 planning.py）
│       ├── factory.py           【新增】build_mode_graph(mode, …) → CompiledStateGraph（react 直用 MVP 图）
│       ├── plan_execute.py      【新增】planner → dispatch → Send×worker → collect → finish
│       └── multi_agent.py       【新增】orchestrator → dispatch → Send×worker → checker 闭环 → finish
├── runtime/runner.py            【修改】astream(subgraphs=True)；按 mode 选图；resume_pending 覆盖子图中断
├── session/
│   ├── migrations.py            【修改】v3：tasks 表（列结构对齐旧版）
│   ├── tasks.py                 【新增】PlanNode / PlanTaskStore（create/get/list_nodes/transition/cancel_blocked）
│   └── service.py               【修改】open_session(mode=…) 传递；send 按 session.mode 路由模式图
└── llm/fake.py                  【修改】剧本扩展：规划 JSON / 检查 verdict 场景（DELTA_FAKE_* aux 变量）

packages/cli/src/delta_agent_langgraph_cli/
├── headless.py                  【修改】重写：退出码 0–5 + 旧版 JSON 报告字段 + KeyboardInterrupt
├── runtime.py                   【修改】RunOptions.mode（EngineMode）；--mode kebab→snake 映射
└── commands/
    ├── chat.py                  【修改】--mode；无 --json 时走 renderer
    └── run.py                   【修改】--mode

scripts/
├── spike_m3_subgraph.py         【新增】M3 spike (k)(l)(m)
└── compare_event_snapshots.py   【修改】签名比对升级：允许文档化的候选可选字段 agent

tests/
├── fixtures/fake-provider-scenes.json      【修改】规划/检查剧本
├── unit/session/test_tasks.py              【新增】tasks 表状态机
├── unit/graph/modes/__init__.py            【新增】
├── unit/graph/modes/test_planning.py       【新增】JSON 解析/环检测/回退
├── unit/graph/modes/test_plan_execute.py   【新增】
├── unit/graph/modes/test_multi_agent.py    【新增】
├── unit/graph/test_bridge_subgraph.py      【新增】ns→agent 映射 + 抑制规则
├── unit/graph/test_parallel_channels.py    【新增】并行分支通道红线断言
├── unit/cli/__init__.py + test_headless_report.py  【新增】退出码判定单测
├── unit/shared/test_events.py              【修改】agent 字段
└── e2e/cli/
    ├── test_headless_exit_codes.py         【新增】0–5 每码至少 1 条
    ├── test_mode_plan_execute.py           【新增】
    └── test_mode_multi_agent.py            【新增】

docs/
└── spike-langgraph-api.md       【修改】M3 spike 小节 (k)(l)(m)
```

---

## A3. 数据结构和接口（类图）

```mermaid
classDiagram
    direction LR

    %% ===== shared 协议 =====
    class AgentEvent {
        <<pydantic CamelModel>>
        +type: Literal[11 类]
        +turn: int?
        +agent: str? = None
        +text / call / result / request / used_pct / usage / error…
    }
    note for AgentEvent "M3 新增唯一协议变更：可选字段 agent（camel 别名 agent）。
子图事件携带 agent 标签（如 plan-execute:1）；
主图事件恒 None，序列化与 M1/M2 兼容。
需重审 event-snapshot-baseline。"

    %% ===== 模式图 =====
    class ModeState {
        <<TypedDict 模式图父级 schema>>
        +messages: Annotated[list, add_messages]
        +input_text: str
        +plan_items: list~PlanItem~
        +node_results: Annotated[list~NodeOutcome~, operator.add]
        +layer: int
        +verdict: str
        +rework_rounds: int
        +usage_totals: dict
        +stop_reason: str
        +stop_note: str
    }
    class PlanItem {
        <<pydantic>>
        +id: str
        +seq: int
        +title: str
        +detail: str
        +depends_on: list~str~
        +agent: str
    }
    class NodeOutcome {
        <<pydantic>>
        +node_id: str
        +seq: int
        +status: Literal[completed, failed, canceled]
        +report: str
        +usage_delta: UsageSummary
        +error: str?
    }
    class WorkerInput {
        <<TypedDict 子图 input schema>>
        +messages / turn / budget / permission / in_flight / todos / summary / heals
        +agent: str
    }
    class WorkerOutput {
        <<TypedDict 子图 output schema>>
        +node_results: list~NodeOutcome~
    }
    class ModeGraphFactory {
        +build_mode_graph(mode, model, registry, limits, assembler, compressor, checkpointer, tasks) CompiledGraph
        -react_compiled: CompiledGraph（MVP 图直接注册为 worker 子图节点）
    }
    class PlanExecuteGraph {
        +planner()  LLM 拆解 + JSON 解析 + 回退单节点
        +dispatch()  tasks 落库 + topo 环检测 + 按层 Send(worker, WorkerInput)
        +worker 子图 = build_react_graph 编译产物（input/output 过滤）
        +collect()  层推进 / 失败级联取消
        +finish()  usage_totals 聚合 → usage_summary + done
    }
    class MultiAgentGraph {
        +orchestrator()  编排拆解
        +dispatch() / worker（同左）
        +checker()  verdict pass/fail；fail → failed 重排 queued + 追加节点
        +finish()
    }
    ModeGraphFactory ..> PlanExecuteGraph
    ModeGraphFactory ..> MultiAgentGraph
    PlanExecuteGraph --> WorkerInput : Send(worker, …)
    PlanExecuteGraph --> WorkerOutput : output schema 过滤
    MultiAgentGraph --> WorkerInput
    ModeState *-- PlanItem
    ModeState *-- NodeOutcome

    %% ===== tasks 持久化 =====
    class PlanNode {
        <<pydantic tasks 表行>>
        +id / session_id / seq / title / detail / depends_on
        +status: queued|running|completed|failed|canceled
        +result / error
    }
    class PlanTaskStore {
        +create(node) str
        +get(node_id) PlanNode?
        +list_nodes(session_id) list~PlanNode~
        +transition(node_id, to, result?, error?) void
        +cancel_blocked(session_id) int
    }
    note for PlanTaskStore "有意偏离：不复刻旧版 claim/租约/心跳/孤儿回收
（Send 原生并行取代竞争领取）；状态机校验保留。"
    PlanExecuteGraph ..> PlanTaskStore : 节点落库/收口
    MultiAgentGraph ..> PlanTaskStore : 审阅读取 + 返工迁移

    %% ===== bridge / runner =====
    class BridgeContext {
        +current_turn: int
        +usage: UsageSummary
        +budget_exhausted: bool
        +agent_by_ns: dict~tuple, str~
        +suppress_subgraph_terminal: bool
    }
    class EventBridge {
        +translate(stream, ctx, usage_sink) AsyncIterator~AgentEvent~
        -on_custom(data, ctx, ns)  agent_bind 消费 + agent 注入
        -on_updates(data, ctx, ns)  子图 confirm_request 携 agent
        -suppress(ns, type) bool  子图 done/usage_summary 抑制
    }
    class AgentRunner {
        +run(session_id, text, mode) AsyncIterator~AgentEvent~
        +continue_run(session_id, resume) AsyncIterator~AgentEvent~
        +resume_pending(session_id) PendingRun?
        -graphs: dict~mode, CompiledGraph~
    }
    EventBridge ..> AgentEvent : agent 注入
    AgentRunner --> ModeGraphFactory : mode ≠ react
    AgentRunner --> EventBridge : astream(subgraphs=True)

    %% ===== headless =====
    class HeadlessReport {
        +status: completed|failed|budget_exhausted|interrupted
        +session_id / result / tool_calls[{id,name}]
        +usage / error_code / exit_code
        +to_json() str
    }
    class ExitCode {
        <<int 契约>>
        OK=0  GENERIC_ERROR=1  ENGINE_FATAL=2
        MAX_TURNS=3  BUDGET_EXHAUSTED=4  INTERRUPTED=5
    }
    HeadlessReport ..> ExitCode
```

---

## A4. 程序调用流程（时序图）

### A4.1 Plan-Execute 主流程 + 子图事件透传（含 worker 内确认自动拒绝）

```mermaid
sequenceDiagram
    autonumber
    participant U as 脚本/终端
    participant CLI as delta-lg run --mode plan-execute --json
    participant HL as HeadlessRunner
    participant Svc as AgentService
    participant R as AgentRunner(mode 图)
    participant G as ModeGraph(plan_execute)
    participant W as worker 子图(MVP ReAct 图, ns=worker:N)
    participant BR as EventBridge
    participant DB as agent.db / tasks 表

    U->>CLI: run "任务" --mode plan-execute --json
    CLI->>Svc: send(session_id, text)
    Svc->>DB: append(user) → hydrate → runner.run(mode=plan_execute)
    R->>G: astream(input, config, stream_mode=[messages,custom,updates], subgraphs=True)
    G->>G: planner 节点：LLM 拆解（text_delta/thinking_delta 透传，turn=1）
    G->>G: dispatch：parse_plan_json（失败回退单节点）→ tasks 落库 → topo 环检测
    alt 环检测失败
        G->>BR: error(计划存在循环依赖) + text_delta + usage_summary + done（root，ns=[]）
    else 正常
        loop 每个拓扑层（层内并行）
            G->>W: Send(worker, WorkerInput{agent:"plan-execute:1", …})
            W->>BR: custom agent_bind{agent}（ns=worker:1）→ 桥接登记 ns→agent
            W->>BR: guard/llm/gate/tools 全部事件（ns 非空 → AgentEvent.agent=plan-execute:1）
            W->>W: confirm interrupt（高危工具）
            W-->>BR: updates __interrupt__（ns 非空）→ confirm_request(agent=plan-execute:1)
            Note over HL: headless fail-safe：Command(resume=[ConfirmResult(approved=False)])
            W->>BR: tools 执行/拒绝 → tool_result(agent=plan-execute:1)
            W->>BR: finish 的 usage_summary/done（ns 非空 → 【抑制】）
            W-->>G: WorkerOutput{node_results:[NodeOutcome]} → operator.add 合并
        end
        G->>DB: transition(completed/failed, result)
        G->>G: collect：下一层 / 全部完成
        G->>G: finish：node_results 聚合 usage_totals → usage_summary + done（root，ns=[]）
    end
    BR->>DB: usage 落库（usage 内部标记累计）+ 消息落库
    BR-->>HL: AgentEvent 流（子图事件带 agent，终止序列唯一）
    HL->>U: JSON 报告 + 退出码 0–5
```

### A4.2 Multi-Agent 检查者闭环（关键分支）

```mermaid
sequenceDiagram
    autonumber
    participant G as ModeGraph(multi_agent)
    participant P as Worker Pool(Send 并行)
    participant CK as checker 节点
    participant DB as tasks 表

    G->>G: orchestrator：拆解 JSON → dispatch 落库 → topo 校验
    G->>P: 第 1 轮 Send×N（multi-agent:1..N）
    P-->>G: node_results 合并 → 节点终态落库
    G->>CK: 审阅消息（[status] title: result/error 逐节点）
    alt verdict=pass 或检查者调用失败
        Note over CK: 调用失败不否定已完成执行（按 pass 收口，对齐旧版）
        G->>G: finish
    else verdict=fail 且 rework_rounds < review_rounds(=1)
        CK-->>DB: failed 节点重排 queued + 追加检查者新计划节点
        G->>P: 第 2 轮 Send×M（agent=multi-agent:N+1..）
        G->>G: 收口：仍有 failed → cancel_blocked + error(节点执行失败…) → 退出码 2
    else verdict=fail 且轮次用尽
        G->>G: 收口（同上）
    end
```

---

## A5. Anything UNCLEAR（待明确事项 + 建议默认值）

| # | 事项 | 矛盾/风险 | 建议默认值 |
|---|------|-----------|-----------|
| 1 | **`AgentEvent` 新增可选字段 `agent`** | Q3 锁 11 类 type 未锁字段，但 `event-snapshot-baseline.md` 锁定 12 字段且 `compare_event_snapshots.py` 对字段集做严格 diff（候选多字段即失败） | 采纳新增字段；T09-1 同步升级比对脚本（候选允许文档化可选字段 agent，type 集合检查保持严格）并重审基线（回写 §2.6 与 baseline 文档）。**需主理人确认** |
| 2 | **headless JSON 报告字段** | 现状 `{sessionId, output, toolCalls, usage, error, exitCode}` vs 旧版 `{status, sessionId, result, toolCalls[{id,name}], usage, errorCode}`；且 `toolCalls` 形态不同 | 对齐旧版字段 + 保留 `exitCode` 兼容字段；M1 E2E 中依赖旧字段的用例随本任务修正 |
| 3 | **调度机制有意偏离** | 旧版 Worker Pool 竞争领取（claim/租约 60s/心跳 15s/孤儿回收）→ M3 改 `Send` 原生并行；tasks 表降级为产品记录（无 claim/lease） | 采纳偏离并回写设计文档 §2（新增 §2.10 模式子图小节）；若主理人要求严格复刻旧版调度，需改为「单节点内 TaskGroup + NodeRunner 平移」方案（不推荐，放弃子图独立检查点能力） |
| 4 | **spike 待钉死项** | (k) Send 并行下 StreamPart.ns 精确形态；(l) Send 分支内 interrupt → 父级 `Command(resume)` 恢复路径与 `resume_pending` 可见性；(m) 注册子图 + input/output schema 过滤在 langgraph 1.2.25 的行为 | T09-1 先实证后开工 T09-3；任一环节证伪则启用预案：wrapper 节点内 `ainvoke` 子图 + 手动向父 custom 通道透传事件（外部契约不变，仅实现路径变化） |

---

## Part B：任务分解

## B1. 依赖包列表

**无新增第三方依赖**。`Send` / `Command` / `subgraphs=True` / input-output schema 均属 `langgraph >=1.2.12,<1.3` 现有低阶原语（红线 10 允许范围）。`operator.add` 为标准库。

## B2. 任务列表（按实现顺序，5 个任务）

> 粒度：每任务 ≥3 个文件；T09-1 为「协议基座 + spike」（M3 的基础设施任务，含协议变更、迁移、实证）。

### T09-1 M3 协议基座：agent 字段 + 退出码常量落地 + tasks 表 + 子图 spike

- **涉及文件**：
  - `packages/shared/src/delta_agent_langgraph_shared/events.py`【修改】
  - `packages/shared/src/delta_agent_langgraph_shared/errors.py`【修改】
  - `packages/core/src/delta_agent_langgraph_core/session/migrations.py`【修改：v3 tasks 表】
  - `packages/core/src/delta_agent_langgraph_core/session/tasks.py`【新增】
  - `scripts/compare_event_snapshots.py`【修改】
  - `scripts/spike_m3_subgraph.py`【新增】
  - `docs/spike-langgraph-api.md`【修改】
  - `tests/unit/shared/test_events.py`【修改】、`tests/unit/session/test_tasks.py`【新增】、`tests/unit/snapshots/`（如受影响）【修改】
- **依赖**：无（T08 已交付）
- **优先级**：P0
- **验收标准**：
  1. `AgentEvent` 增 `agent: str | None = None`（camel 别名 `agent`）；缺省 None 时 `model_dump(by_alias=True)` 与既有 golden 逐字段一致；`uv run scripts/compare_event_snapshots.py --compare` 通过（脚本升级为允许文档化可选字段）。
  2. `errors.py` 退出码 0–5 注释更新为 A1.3 落地口径（去「占位」），常量值不变。
  3. migration v3 建 `tasks` 表（列结构对齐旧版 `session/tasks.py`：id/session_id/seq/title/detail/depends_on_json/status/result/error/created_at/updated_at）；`PlanTaskStore` 状态机测试：`queued→running→completed|failed|canceled`、`failed→queued`、非法迁移抛 `StorageError`、`cancel_blocked` 级联。
  4. spike 报告（`docs/spike-langgraph-api.md` 增补）钉死三问：(k) `Send` 并行下 v2 StreamPart 的 `ns` 精确形态（root 是否恒空元组、每分支 ns 是否可区分）；(l) Send 分支内子图 interrupt → 父级 `astream(Command(resume=[...]))` 恢复路径 + `aget_state().tasks[*].interrupts` 可见性；(m) 注册编译子图为节点（`add_node(..., input=..., output=...)`）时 input/output 过滤与共享 checkpointer 行为（worker 内 state 写不回父图）。任一证伪立即回报主理人启用 A5-4 预案。

### T09-2 headless 完整协议 + `run/chat --json` + `--mode` 参数（退出码 0–5）

- **涉及文件**：
  - `packages/cli/src/delta_agent_langgraph_cli/headless.py`【修改：重写】
  - `packages/cli/src/delta_agent_langgraph_cli/runtime.py`【修改】
  - `packages/cli/src/delta_agent_langgraph_cli/commands/chat.py`【修改】
  - `packages/cli/src/delta_agent_langgraph_cli/commands/run.py`【修改】
  - `packages/core/src/delta_agent_langgraph_core/session/service.py`【修改：open_session(mode)】
  - `tests/unit/cli/__init__.py`、`tests/unit/cli/test_headless_report.py`【新增】
  - `tests/e2e/cli/test_headless_exit_codes.py`【新增】、受影响的既有 E2E 断言【修改】
- **依赖**：T09-1
- **优先级**：P0
- **验收标准**：
  1. 退出码 0–5 每码至少 1 条自动化测试，判定顺序与优先级对齐 A1.3：0=scripted 正常；1=Provider 解析失败/会话编排异常；2=`error` 剧本（**现状误返 1，修正**）；3=轮次上限剧本（文案「已达最大轮次上限」为判定契约）；4=`burn` 剧本（优先级高于 failed）；5=模拟 SIGINT（status=interrupted，仍输出 JSON）。
  2. JSON 报告字段对齐旧版（A1.5）：`status/result/toolCalls[{id,name}]/usage{inputTokens,outputTokens,cost}/errorCode`，保留 `exitCode`；`chat <任务>` 无 `--json` 走 renderer 流式渲染（现状误输出 JSON，修正）。
  3. `--mode react|plan-execute|multi-agent`（kebab）参数接入 chat/run，`RunOptions.mode` 存 snake 口径 `EngineMode`，`open_session(mode=…)` 落 sessions.mode 列；react 模式行为与 M2 完全一致（回归）。
  4. headless fail-safe 自动拒绝保留（含多条 confirm 连续拒绝，上限循环保留）；`ask_user` 维持 D-3 fail 口径。

### T09-3 模式图基座 + Plan-Execute 子图 + 桥接层子图透传

- **涉及文件**：
  - `graph/modes/__init__.py`、`graph/modes/state.py`、`graph/modes/planning.py`、`graph/modes/factory.py`、`graph/modes/plan_execute.py`【新增】
  - `graph/state.py`、`graph/nodes/guard.py`【修改：agent 通道 + agent_bind】
  - `graph/bridge.py`【修改：ns→agent、agent_bind、子图终止事件抑制】
  - `runtime/runner.py`【修改：subgraphs=True、按 mode 选图、resume_pending 子图中断】
  - `llm/fake.py`、`tests/fixtures/fake-provider-scenes.json`【修改：规划剧本】
  - `tests/unit/graph/modes/{__init__,test_planning,test_plan_execute}.py`、`tests/unit/graph/test_bridge_subgraph.py`【新增】
- **依赖**：T09-1（T09-2 可并行）
- **优先级**：P0
- **验收标准**：
  1. 规划逻辑平移对齐旧版：`PLANNER_INSTRUCTION` 逐字一致；宽松 JSON 提取；解析失败回退单节点（fallback 文本=整体任务）；序号依赖越界/自引用忽略；`topo_layers` 环检测 → `error(计划存在循环依赖，无法执行)` + `text_delta(计划拆解失败，终止)` + 终止序列。
  2. 并行执行：dispatch 按拓扑层 Send；层内 worker 并行、层间串行；worker 事件带 `agent=plan-execute:{seq}`；**并行分支只写父级 `node_results`（operator.add）**——单测构造双 worker 同 super-step 断言无 `InvalidUpdateError`。
  3. 事件透传契约：`astream(subgraphs=True)` 下桥接产出——子图事件 `agent` 非空、主图事件恒 None；worker 级 `done`/`usage_summary` 被抑制；整个流以**唯一** mode 级 `done` 结尾；usage 落库仅按聚合后的 usage_summary 行（节点级 usage 内部标记照常累计进 BridgeContext）。
  4. worker 内 interrupt：headless 自动拒绝恢复后该 worker 恰执行一次副作用；`confirm_request` 事件带 agent 标识；tool_call_start×N → confirm_request×k → tool_result×N 顺序契约在子图事件上同样成立。
  5. 节点失败：worker error → transition(failed) → collect 级联 cancel_blocked → `error(存在执行失败的节点，已取消下游依赖)` + `text_delta(节点执行失败，终止)`；usage_totals 由 `node_results[].usage_delta` 聚合，budget 累计进 worker 各自 state 且随检查点恢复。
  6. Fake 剧本：新增规划场景（planner 输出 JSON 节点数组），零网络单测可跑通全链路。

### T09-4 Multi-Agent 子图（编排 / Worker Pool / 检查者闭环）

- **涉及文件**：
  - `graph/modes/multi_agent.py`【新增】
  - `graph/modes/planning.py`【修改：CHECKER_INSTRUCTION + verdict_of】
  - `graph/modes/factory.py`【修改：注册 multi_agent】
  - `session/tasks.py`【修改：如需 failed→queued 返工迁移支持】
  - `tests/unit/graph/modes/test_multi_agent.py`【新增】、`tests/fixtures/fake-provider-scenes.json`【修改：检查剧本】
- **依赖**：T09-3
- **优先级**：P1
- **验收标准**：
  1. `CHECKER_INSTRUCTION` 与 `_verdict_of` 判定逐字对齐旧版（`"fail"` 或「未通过」判 fail，否则 pass）。
  2. 闭环：第 1 轮并行执行 → checker 审阅（消息格式 `[status] title: body` 逐节点）→ pass 收口；fail 且 `rework_rounds < review_rounds(=1)` → failed 节点重排 queued + 追加 checker 新计划节点（`fallback=False`）→ 第 2 轮并行；fail 但既无失败节点也无新计划 → 终止；轮次用尽 → 收口。
  3. 检查者调用自身失败 → 按 pass 收口（不否定已完成执行）；收口时仍有 failed → cancel_blocked + error（退出码 2 由 T09-2 判定）。
  4. worker `agent=multi-agent:{seq}`；返工轮次的 worker 标签 seq 连续递增；事件抑制/聚合规则与 T09-3 一致。

### T09-5 M3 集成验收：三模式 E2E + 退出码×模式矩阵 + 红线断言

- **涉及文件**：
  - `tests/e2e/cli/test_mode_plan_execute.py`、`tests/e2e/cli/test_mode_multi_agent.py`【新增】
  - `tests/unit/graph/test_parallel_channels.py`【新增】
  - `README.md`【修改：--mode 说明】
- **依赖**：T09-2、T09-3、T09-4
- **优先级**：P0
- **验收标准**：
  1. `delta-lg run "任务" --mode react|plan-execute|multi-agent --json`（隔离 HOME + DELTA_FAKE_PROVIDER）三模式零网络通过；报告含 agent 标识断言（子 Agent 事件可单独观察——US-L06）。
  2. 退出码×模式矩阵回归：三模式 × {0 成功, 2 引擎致命（环检测/节点失败）, 3 轮次上限, 4 预算} 至少各 1 条（5/1 已在 T09-2 覆盖，与 mode 无关）。
  3. 红线断言：并行双 worker 同 super-step（含 confirm 分支）父图无通道冲突；`tool_call_start×N → confirm_request×k → tool_result×N` 与「唯一 done」契约在模式图事件流上成立；子图事件 agent 非空、主图事件 agent 为 None。
  4. MVP 回归：react 模式全套既有事件快照 / 幂等 / 断点续跑测试不回归；`uv run pytest` 全绿、`ruff check` 全绿、CI macos+windows 双平台绿。
  5. 输出「设计文档回写清单」（A5-1/2/3 项）交主理人决定是否回写。

## B3. 共享知识（跨文件约定，含与既有红线的衔接）

1. **事件协议（红线 1 补充）**：11 类 type 不变；M3 唯一新增是 `AgentEvent.agent` 可选字段——**主图事件恒 None**；子图事件由桥接层注入，节点内不得自行填 agent。内部标记新增 `{"type":"agent_bind","agent":…}`（仅 custom 通道流转，桥接消费后不泄漏）。
2. **桥接层单点（红线 10 补充）**：`ns` 读取、agent 映射、子图终止事件抑制只在 `graph/bridge.py`；runner 是唯一开启 `subgraphs=True` 的位置。
3. **state 纪律（红线 4 补充）**：并行分支（Send）只允许写带 reducer 的通道 `node_results`（`operator.add`）；`AgentState.agent` 与 `ModeState` 其余 LastValue 通道均遵守「同一 super-step 单写者」；reducer 例外清单（`messages: add_messages`、`node_results: operator.add`）须回写设计 §2.2。
4. **interrupt 红线（红线 3 不变）**：worker 子图内 interrupt 仍只在 confirm 节点；模式图节点（planner/orchestrator/dispatch/checker/collect/finish）**禁止** interrupt。
5. **事件顺序契约（红线 2 补充）**：模式图下整体流仍以唯一 `done` 结尾；worker 级 `done`/`usage_summary` 一律抑制；`usage_summary` 仅 mode 级 finish 发出一次。
6. **退出码契约**：判定顺序 5/1（try 内）→ 4 → (3|2) → 0；轮次上限判定文案「已达最大轮次上限」为跨版本稳定契约，禁止改动 finish 文案。
7. **模式文案契约（对齐旧版）**：`计划存在循环依赖，无法执行` / `计划拆解失败，终止`（plan-execute）、`任务拆解失败，终止`（multi-agent）、`存在执行失败的节点，已取消下游依赖` / `节点执行失败，终止`；planner/编排/检查复用 `text_delta/thinking_delta`，节点级 done/usage_summary 抑制。
8. **tasks 表**：v3 迁移只增不改；状态机迁移表对齐旧版（`queued→running|canceled`、`running→completed|failed|canceled`、`failed→queued`）；claim/租约/心跳不复刻（有意偏离，A5-3）。
9. **快照基线**：`agent` 字段落地后重审 `event-snapshot-baseline.md`（PINNED_COMMIT 口径不变；比对脚本升级须保持「多 type 即失败」的严格性）。
10. **文档锚点**：新模块文档头标注「本模块的 X 指的是…不是…」（modes/*：「模式子图」不是「多引擎」；tasks.py：「计划节点」不是「todo_write 待办」）；两处有意偏离（调度机制、report 字段对齐）显式标注。

## B4. 任务依赖图

```mermaid
graph TD
    T091[T09-1 协议基座：agent 字段+退出码+tasks 表+子图 spike] --> T092[T09-2 headless 完整协议+退出码 0–5+--mode]
    T091 --> T093[T09-3 模式图基座+Plan-Execute 子图+桥接透传]
    T092 --> T095[T09-5 M3 集成验收：三模式 E2E+退出码矩阵+红线断言]
    T093 --> T094[T09-4 Multi-Agent 子图：编排/Worker/检查者闭环]
    T094 --> T095
```
