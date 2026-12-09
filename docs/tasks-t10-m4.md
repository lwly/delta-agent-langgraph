# T10（M4）任务分解：Web host（`serve --port 8108`）+ 记忆 + Skills + 检索 + `replay`

> 版本：v1.0 ｜ 日期：2026-12-09 ｜ 作者：架构师
> 上游输入：`docs/design-langgraph-rewrite.md` §2/§8/§9 T10 行、`docs/prd-langgraph-rewrite.md`（P1-04～P1-08 / F19–F23 / §9 Q7）、`docs/tasks-t09-m3.md`（分解格式基准）
> **Q7 已拍板（2026-12-09）**：复用 TS 版 Vue 构建产物原样对接，Python 后端与 TS 版 HTTP/SSE 契约**线级兼容**。
> 契约核实来源（逐文件逐行核实，禁止凭印象）：TS 版仓库 `~/work/project/delta-agent`；行为口径来源：旧版 Python `~/work/project/delta-agent-python`
> 现状基线：M1+M2+M3（T01–T09）已交付，**350 passed / ruff 全绿**
> 状态：待主理人确认 §A5 待明确事项（9 项，均附建议默认值）

---

## Part A：实现方案

## A0. TS 版契约核实结论（Q7 前置，本次分解核心增量）

### A0.1 三版仓库定位（Glob 实测）

| 版本 | 路径 | 说明 |
|------|------|------|
| TS 版 | `~/work/project/delta-agent` | pnpm workspace；`packages/{shared,core,cli,host,web,desktop,plugins}`；**Vue 构建产物现成**：`packages/web/dist/`（index.html + assets/*.{js,css,js.gz,css.gz} + favicon.svg，资产路径为绝对路径 `/assets/…`） |
| 旧 Python 版 | `~/work/project/delta-agent-python` | 记忆/Skills/检索/replay 的行为口径来源 |
| 本 LangGraph 版 | `~/work/project/delta-agent-langgraph` | packages/{shared,core,cli,host}；host 目前仅 pyproject.toml 占位 |

TS 版 HTTP/SSE 服务端在 `packages/core/src/server/`（不在 host 包——TS host 包只是 serve runtime 组装层）；Vue 前端 API 消费面在 `packages/web/src/api/client.ts`（1346 行）+ `stores/chat.ts`（SSE 事件消费，L206–475）+ `stores/workspace.ts`（首屏 boot，L50–165）。

### A0.2 契约基座结论（先说结论）

1. **TS 版线上事件 ≠ 旧版 Python 11 类事件 ≠ 本版 core 内部事件**。TS 版 `AgentEvent`（`packages/shared/src/index.ts` L183–247）与旧版 `delta_agent_shared/events.py` 的 11 类协议**字段名与事件集均有实质差异**（详见 A0.5）。Q7 的「线级兼容」必须由 **host 侧 wire 整形层**（本设计 `host/wire.py`）把本版 core 的 11 类内部 `AgentEvent` 翻译成 TS 线上形状；**core 内部事件模型不动**（红线 1 不破）。
2. **SSE 不是直接转发 AgentEvent**。TS SSE 推送的是 `HubEvent = AgentEvent | 4 类桥接控制事件`（`packages/core/src/server/hub.ts` L66–73）：`state` / `ask_user` / `run_error` / `git_notice`。Vue chat store 消费的事件集见 A0.5 表尾。
3. **确认流是「pending 注册表 + 全量答复后一次 resume」**：`POST /confirm` 逐张回填（`requestId + decision`），全部应答后 host 合成一次 `Command(resume=[ConfirmResult,...])`（对照本版 confirm 节点 interrupt 载荷 `{"kind":"delta_confirm","requests":[...]}`，resume 值为**按 requests 顺序对齐的 ConfirmResult 列表**——与 CLI 确认卡同口径，见 A0.6）。
4. **TS 版 CLI serve 无鉴权**（`http.ts` L104–106/L181–190：仅桌面宿主注入 `authToken` 时校验 `x-delta-auth` 头或 `?auth=` 参数）；**Vue 全部走同源相对路径**（`client.ts` L255–264 `fetch(p)`），端口无关、无 CORS 需求 → 本版 8108 可直接承接，**不做鉴权、不做 CORS**（默认，见 §A5-9）。
5. **端口**：TS serve 为 7902（托管）/7900（--dev）（`packages/cli/src/builtin-commands/mount.ts` L633–650）。本版按 PRD 8.2 维持 **8108**（与两形态都不冲突）。

### A0.3 HTTP 路由契约总表（证据 = TS 源码文件:行号）

错误响应统一形状 `{"error": "<message>"}`（`http.ts` L126–127），**不是** `{code,data,message}`。本版处置列：**实现**（P0）/ **stub**（返回空集合/固定值，防 UI 报错）/ **501/404 降级**（UI 面板报错但主链路不受影响）。

**项目（`server/builtin-routes/projects.ts` L17–145）**

| 方法 路径 | 请求 → 响应 | 证据 | 本版处置 |
|---|---|---|---|
| GET `/api/projects?session_kind=chat` | → `ProjectRow[]` `{id,name,root_path,created_at,session_count}` | projects.ts L18–25；client.ts L907–911 | 实现（session_count 只计未删会话） |
| POST `/api/projects` | `{root}` → `ProjectRow` | projects.ts L30–39 | 实现（复用 service.ensure_project 口径） |
| DELETE `/api/projects/:id` | `{confirmName, hard?}` → `{ok}` | projects.ts L42–55 | 实现（confirmName 校验项目名） |
| POST `/api/projects/:id/rename` | `{name}` → `{id,name}` | projects.ts L71–83 | 实现 |
| GET `/api/projects/:id/files?q=` | → `{files: string[]}` | projects.ts L58–68 | 实现（项目根内相对路径，忽略目录/软链过滤从简） |
| POST `/api/projects/:id/reveal` | → `{ok}` | projects.ts L86–101 | 实现（open/explorer/xdg-open） |
| GET `/api/projects/:id/activity(+/stream)` | activity 聚合 | projects.ts L104–145 | 501 降级（无消费方在主链路） |

**会话（`server/builtin-routes/sessions.ts` L32–218）**

| 方法 路径 | 请求 → 响应 | 证据 | 本版处置 |
|---|---|---|---|
| POST `/api/projects/:id/sessions` | `{title?,model?,mode?}` → `SessionRow` | sessions.ts L34–52 | 实现（mode 传 react/plan_execute/multi_agent） |
| GET `/api/projects/:id/sessions?limit=&before=&kind=chat` | → `SessionRow[]` 或 `SessionPage{sessions,has_more,next_cursor}` | sessions.ts L54–73；client.ts L938–944 | 实现（cursor = `updated_at\|id` 复合游标） |
| GET `/api/sessions/:id` | → `{session, messages}` | sessions.ts L77–86 | 实现 |
| GET `/api/sessions/:id/meta` | → `{session}` | sessions.ts L89–99 | 实现 |
| GET `/api/sessions/:id/messages?limit=&before=&after=` | → `{messages:[{seq,message}],has_more,next_before}` | sessions.ts L103–123 | 实现（seq = messages 表 seq；tool 消息摘要化 INLINE 4000/head 1200 + `contentTruncated/contentLength`） |
| GET `/api/sessions/:id/messages/:seq/content` | → `{seq,message}` | sessions.ts L126–141 | 实现（懒加载全文） |
| PATCH `/api/sessions/:id` | `{title?}` 或 `{model?}` → `{ok:true}` | sessions.ts L144–160 | 实现 |
| DELETE `/api/sessions/:id?hard=` | → `{ok}`；运行中 409 | sessions.ts L199–216 | 实现（409 文案对齐） |
| GET/PATCH `/api/sessions/:id/permission` | GET→`{mode}`；PATCH `{mode, confirmed?}`；yolo 无 `confirmed:true` → 400；非法 mode → 400 | sessions.ts L163–196 | 实现（PATCH 写 `self.permission`，未决运行下一条消息生效——对齐 TS「下一轮生效」语义） |

**会话动作（`server/builtin-routes/sessions-detail.ts`）**

| 方法 路径 | 请求 → 响应 | 证据 | 本版处置 |
|---|---|---|---|
| POST `/api/sessions/:id/messages` | `{input, images?}` → **202** `{ok:true,running:true}`；input 空 → 400；运行中 → **409** | sessions-detail.ts L146–169 | 实现（202 后台跑，事件走 SSE） |
| POST `/api/sessions/:id/abort` | → `{ok:bool}` | sessions-detail.ts L173–179 | 实现（取消运行任务；pending 确认全拒绝收尾） |
| POST `/api/sessions/:id/pause` | → 200 `{ok}` / 409 | sessions-detail.ts L182–189 | 实现（默认语义见 §A5-1：abort + status=paused + state{running:false,paused:true}；发消息恢复） |
| POST `/api/sessions/:id/confirm` | `{requestId, decision}` → 200 `{ok}` / 404 `no pending confirm` | sessions-detail.ts L253–262 | 实现（口径见 A0.6） |
| POST `/api/sessions/:id/answer` | `{requestId, answer}` → 200 `{ok}` / 404 | sessions-detail.ts L266–274 | 实现（ask_user 回填通道） |
| GET `/api/sessions/:id/runs` | → `RunSummary[]` | sessions-detail.ts L14–20；core/session/service.ts L264–290 | 实现（切分口径见 A0.7） |
| GET `/api/sessions/:id/runs/:seq` | → `RunTimeline` / 404 | sessions-detail.ts L23–31；service.ts L292–347 | 实现 |
| POST `/api/sessions/:id/plan` | 计划审批回填 | sessions-detail.ts L278–293 | 404 降级（本版无 plan 审批 interrupt） |
| POST `/api/sessions/:id/fork`、`/export`、`/git`、`/branches`、`/checkout`、`/worktree`、`/terminal`、`/budget/extend`、GET `/background-tasks` | F-37/46/47/49/54 等 | sessions-detail.ts L34–143/194–238/244–251 | 404/501 降级（不在 M4 范围；git 底栏数据源失败静默） |

**系统/杂项**

| 方法 路径 | 响应 | 证据 | 本版处置 |
|---|---|---|---|
| GET `/api/running-sessions` | `{ids, projects?}` | client.ts L1026 | 实现（in-process running 注册表） |
| GET `/api/trash` / POST `/api/trash/restore/:kind/:id` / DELETE `/api/trash/:kind/:id` / POST `/api/trash/purge-batch` | `TrashItem[]` / `{ok}` / `PurgeBatchResult` | client.ts L1106–1110 | 实现（store 增 list_trash/hard_delete/restore） |
| GET `/api/search?q=` | `SessionRow[]`（标题检索） | search.ts L27–32 | 实现（sessions.title LIKE） |
| GET `/api/search/messages?q=&mode=` | `MessageHit[]` `{messageId,sessionId,sessionTitle,role,content,snippet,at,score,via}` | search.ts L10–24；client.ts L1113–1117 | 实现（FTS5+LIKE，via='fulltext'，semantic 降级全文——对齐旧版 P1-04 口径） |
| GET `/api/skills?projectId=` | `{skills:[{name,description,layer}],errors}` | skills.ts L32–52 | 实现（LG 双层发现：`~/.delta-lg/skills` + `<root>/.delta-lg/skills`，layer='user'/'project'） |
| GET `/api/skills/detail?projectId=` | `SkillDetailResponse`（layers/availability/shadowing） | skills.ts L56–105 | 实现（builtin 层恒空数组） |
| POST `/api/skills/:name` / DELETE `/api/skills/:name?scope=` | `{ok,path}` / `{ok}` | skills.ts L108–158 | 实现（SKILL.md 写盘，frontmatter 含 triggers/toolsAllowlist） |
| GET `/api/skill-hub*` / `/api/market*` | 市场目录/安装 | skills.ts L162–284 | 501 降级（设置页市场面板报错，主链路无碍） |
| GET `/api/memory?scope=&kind=&status=&q=` | `{items,usage?}` / `?q=` → `{hits}` | memory.ts L42–58 | 实现（DTO 映射见 A0.8） |
| GET `/api/memory/trash`、POST `/api/memory`、PATCH/DELETE `/api/memory/:id`、POST `/api/memory/:id/{approve,reject,restore}`、POST `/api/memory/batch`、POST `/api/memory/recall`、GET `/api/memory/export` | CRUD + 审批 + 召回预览 | memory.ts L8–168 | 实现（approve=no-op `{ok:true}`、reject=软删，见 §A5-6） |
| GET `/api/tools` | `{items:[{name,description,danger}]}` | client.ts L1029–1032 | 实现（15 内置 + mcp 登记工具） |
| GET `/api/status` | `{cron:{running:false,mode:'off'}}` | client.ts L1198 | stub |
| GET `/api/plugins` | `{plugins:[],views:[]}` | client.ts L1199 | stub |
| GET `/api/experts`、GET `/api/sessions/:id/expert` | `{experts:[],errors:[]}` / `{bound:null,missing:false,mode_forced:false}` | client.ts L948–958 | stub（消费方 try/catch 静默） |
| GET `/api/external-agents` | `{agents:[]}` | client.ts L1036 | stub（sidebar/Workbench try/catch） |
| GET `/api/usage/summary|sessions`、`/api/settings/budget`、`/api/settings/context-window`、GET `/api/mcp`、`/api/logs*`、`/api/sessions/:id/context`、`/api/models/routing`、worker-tasks/inbox/router、browse、`/api/cron*` | — | client.ts L1074–1207 | usage/budget 聚合 P1；其余 501/404 降级（`/api/mcp` 可低成本映射 LG mcp.json，列 P1 可选） |
| GET `/ws/terminal` 升级 | — | http.ts L226–251 | 不实现（升级直接关闭） |

**SSE（`server/builtin-routes/sessions-stream.ts` L6–28）**

| 项 | 契约 | 本版处置 |
|---|---|---|
| GET `/api/sessions/:id/events` | 200 `text/event-stream` + `cache-control: no-cache` + `connection: keep-alive`；**连入首帧** `data: {"type":"state","running":bool,"paused":bool}`；此后逐事件 `data: <json>\n\n`；**心跳** `: ping\n\n` 每 15s；连接关闭即退订 | 实现逐字节对齐 |
| 多客户端 | hub.subscribe 每连接独立订阅 | 实现 |
| 断线重连 | Vue 用原生 EventSource 自动重连（`web/src/api/sse.ts` L8–18），重连后重新走首帧 state；**无 Last-Event-ID 逻辑**（spike (n) 已核实：重连期间错过的事件不补发，UI 靠 done 后 `after=lastSeq` 增量拉取自愈，chat.ts L448–456） | 行为天然对齐，无需额外实现 |

### A0.4 TS 线上事件集（HubEvent）与 Vue 消费面

TS `HubEvent`（hub.ts L66–73）= `AgentEvent`（shared/index.ts L183–247）∪ 控制事件：

```
state {running, paused?} ｜ run_error {message} ｜ git_notice {message}
ask_user {requestId, question, options?}
```

Vue chat store（`stores/chat.ts` L206–475）实际消费：`state / text_delta / thinking_delta / turn_start(忽略) / tool_call_start / tool_result / confirm_request / plan_approval_request(本版不会出现) / ask_user / compact_done / budget_alert / budget_exhausted / budget_degraded(本版不会出现) / plan_created|plan_updated|subtask_*|review_verdict(本版不会出现) / expert_delegate_*(本版不会出现) / error / run_error / git_notice(本版不会出现) / done`。**未消费的 type 进 default 分支忽略** → host 只需发出 A0.5 映射表覆盖的事件，不必复刻 TS 全部 25 类。

### A0.5 事件逐字段比对（本版 events.py ↔ TS index.ts）与适配方案

比对对象：本版 `packages/shared/src/delta_agent_langgraph_shared/events.py` L45–74（11 类 + camelCase 别名）vs TS `packages/shared/src/index.ts` L183–247。**逐字段差异如下，全部由 `host/wire.py::WireAdapter` 在 host 进程内调和，core 不改**：

| # | 本版 core 内部事件（字段） | TS 线上事件（字段） | 差异 | wire 整形规则 |
|---|---|---|---|---|
| 1 | `turn_start`：**无此类型**（turn 是事件字段） | `turn_start {turn}` | 事件集差异 | 适配器检测 `ev.turn` 相对上条事件变化时合成一条 `{"type":"turn_start","turn":n}`（Vue 忽略，仅对齐线上序） |
| 2 | `text_delta {turn,text}` | `text_delta {text}` | turn 冗余 | 去 turn |
| 3 | `thinking_delta {turn,text}` | `thinking_delta {text}` | 同上 | 去 turn |
| 4 | `tool_call_start {turn,call:{id,name,arguments}}` | `tool_call_start {call:{id,name,argsJson,args?}}` | **字段名 arguments→argsJson**；TS 可选带解析后 args | `arguments` 值原样赋给 `argsJson`；同时 `json.loads` 成功则附 `args`（失败省略）；登记 `callId→name` 簿记供 #5 回填 |
| 5 | `tool_result {turn,result:{callId,ok,output,error}}` | `tool_result {call, result:{callId,name,ok,content,error?,meta?}, ms}` | **output→content**；TS 增 `name`/`call`/`ms`/`meta` | `output`→`content`；`name` 取簿记；`call` 取对应 tool_call_start 的 call；`ms` 用适配器本地计时（收到 start→result 的墙钟差）；`meta` 本版无沙箱徽标 → 省略 |
| 6 | `confirm_request {turn,request:{id,tool,args,reason}}` | `confirm_request {request:{id,tool,args,reason}}` | turn 冗余；request 四字段**同形** | 去 turn；hub 登记 pending（id=ConfirmRequest.id，同 interrupt 内 r1..rk 唯一） |
| 7 | `budget_warning {turn,used_pct}` | `budget_alert {level,usedTokenPct,usedCostPct}` + 耗尽再发 `budget_exhausted {summary}` | **事件拆分**：TS 分 50%/80%/100% 三级 alert 与 exhausted 两类 | `used_pct≥1` → `budget_alert{level:1.0,usedTokenPct:pct,usedCostPct:0}` + `budget_exhausted{summary=旧版耗尽文案}`；`used_pct≥0.8` → `budget_alert{level:0.8,…}`；`usedCostPct` 本版 cost 恒 0 → 恒 0（§A5-3） |
| 8 | `compact_start {turn,before_tokens}` | `compact_start {}` | TS 无载荷 | 载荷丢弃，仅发 `{"type":"compact_start"}` |
| 9 | `compact_done {turn,after_tokens,text,…}`（本版还有 before_tokens） | `compact_done {beforeTokens,afterTokens}` | turn/text 冗余 | 只保留 beforeTokens/afterTokens |
| 10 | `usage_summary {turn,usage:{inputTokens,outputTokens,cost}}` | `usage {usage:{inputTokens,outputTokens,costUsd?}}` | **事件改名 + cost 字段名 cost→costUsd** | type 映射 + 字段映射；Vue 不消费 usage 事件（default 忽略），保留为对齐线上形状 |
| 11 | `error {turn,error:{message,retriable,fatal}}` | `error {message, fatal}` | **嵌套 error 载荷拍平**；retriable 无对应 | `{"type":"error","message":error.message,"fatal":error.fatal}` |
| 12 | `done {turn,usage}` | `done {usage, subagents?, exitCode?}` | turn 冗余；TS 可选 subagents | `usage` 映射同 #10；mode 图收尾可附 `subagents=worker 数`（§A5-8），react 不带 |
| 13 | （无） | `state {running, paused?}` | hub 控制事件 | hub 在 send 开始 / 运行结束 / SSE 连入 / pause 时发布（对齐 hub.ts L348–349/L424/L765/L1193 时机） |
| 14 | `ask_user`：本版是工具（headless fail，D-3），交互式经 `ctx.ask_user` 通道 | `ask_user {requestId, question, options?}` HubEvent + `POST /answer` 回填 | 机制差异 | host 提供异步 responder：publish `ask_user` + `asyncio.Future` 等待 `/answer`（requestId 由 hub 生成）；超时/abort 取消 Future → 工具收 fail（§A5-2） |
| 15 | （无对应） | `run_error {message}` | hub 控制事件 | `service.send` 前置抛错（会话不存在等已在 HTTP 层 404；运行期异常）→ hub 捕获后 publish `run_error` + `state{running:false}`（对齐 hub.ts L736–758/L1185） |
| 16 | `agent` 字段（M3 新增，子图事件非空） | TS 无此字段 | wire 差异 | 线上**丢弃 agent 字段**（Vue 无消费；tool_result 的 meta.agent_name 通道本版无专家团，不产出） |

> **结论**：不存在「不可调和」差异——16 项差异全部可在 host 整形层调和，无需改 shared/events.py，无需新增事件类型（红线 1/G3 完整保持）。需要主理人知悉的裁决点仅 §A5-3（usedCostPct 恒 0）与 §A5-8（done.subagents）。

### A0.6 `POST /confirm` 载荷 ↔ `Command(resume=...)` 口径

- TS 载荷：`{requestId: string, decision: ConfirmDecision}`；`ConfirmDecision = {kind:'allow'} | {kind:'allow_session', tool} | {kind:'reject', reason?} | {kind:'edit', args}`（shared/index.ts L251–255）。
- 本版 resume 口径：confirm 节点 `interrupt({"kind":"delta_confirm","requests":[ConfirmRequest×k]})`，恢复值 = **与 requests 等长同序**的 `ConfirmResult{approved, reason?, args?}` 列表（`tools/base.py` L27–33；CLI 确认卡同口径）。
- host 映射（hub 维护「本 run pending 注册表」：`requestId → (index, tool)`，run 结束清空）：
  - `allow` → `ConfirmResult(approved=True)`
  - `allow_session {tool}` → `ConfirmResult(approved=True)` **且** `gateway.allow_session(tool)`（会话级放行）
  - `reject {reason}` → `ConfirmResult(approved=False, reason=reason)`
  - `edit {args}` → `ConfirmResult(approved=True, args=args)`（confirm 节点复验 required，与 T04 验收一致）
  - 未知 requestId → 404（对齐 TS `no pending confirm`）
- **一次 resume 时机**：k 张确认卡逐张 POST；hub 每收到一答登记；**当全部 k 个 pending 均有答案** → 按 index 排序合成 `Command(resume=[...])` → `runner.continue_run(session_id, cmd)` → 事件继续流向 SSE。abort 时未决卡自动全拒绝恢复（fail-safe 收尾，运行态干净）。

### A0.7 回放（runs/timeline）切分口径（TS service.ts L264–347）

- `RunSummary {index, startedAt, endedAt, userPreview(前 80 字), messages, toolCalls, afterIndex}`：按 messages 表**逐 user 行开启新 run**、其后 assistant/tool 归入当前 run（与旧版 replay `split_tasks` 同口径，`delta-agent-python/.../commands/replay.py` L28–38）；`afterIndex` = 首 user 行在全量消息数组的下标（本版 = seq-1 口径换算，前端仅用于「从此重跑」入口，本版无 fork → 仍照实下发）。
- `RunTimeline.steps`：`user{text}` / `assistant{text}` / `tool_call{name,argsJson,result?{ok,content,at}}`；tool 行按 `toolCallId` 配对进对应 tool_call step，配不上则自成一个 `name='tool'` 步骤；`ok` 由 tool 消息 content 尝试 `JSON.parse().ok !== false` 判定（service.ts L334–340）——本版落库 tool content 为 Observation 文本 → 恒按默认 `ok=true`（差异知悉项，接受）。

### A0.8 记忆 DTO 映射（TS MemoryItem ↔ 本版 memories 表）

Vue 记忆面板消费 TS `MemoryItem`（client.ts L286–303：scope/kind/importance/confidence/status/superseded_by…）。本版 memories 表为**旧版 Python 口径**（P1-05 拍板：`memory/store.py` L31–43：id/project_id/layer/content/keywords/score/access_count/last_accessed_at/created_at/updated_at）。**单一存储、host DTO 适配**（不做第二套存储）：

| TS MemoryItem 字段 | 取值（LG memories 行） |
|---|---|
| scope | `project_id == "__user__"` → `'user'`；否则项目 id |
| kind | `layer`（'l1'/'l2'/'l3'） |
| keywords | `",".join(keywords_json)` |
| importance / confidence | 0.5 / 0.8（本版无此维度，固定值） |
| status | 恒 `'confirmed'`（本版无自动提炼 pending 流） |
| access_count / last_access_at | 直取 |
| source / superseded_by | null |
| created_at / deleted_at | ISO→epoch ms（TS 数值口径） |
| score | 召回预览（`?q=`/`/recall`）时附带 |

面板写入口映射：`POST /api/memory {scope,kind,content}` → scope='user' → L1 save_fact；scope=项目 id → L3 save_note（kind 仅作展示标签不映射层）；keywords 字符串拆分传入。

### A0.9 Skills 发现口径（TS 面板 ↔ 旧版 agent 工具）

- TS `SkillDetailView`（client.ts L532–552）含 `triggers/toolsAllowlist/references/body/layer/dir/shadowing`；TS SKILL.md frontmatter 解析这些键（`server/skill-hub.ts` / `config-store.ts`）。
- 旧版 agent 侧（P1-06 拍板口径）只解析 name/description + 两阶段加载（`delta-agent-python/.../skills/loader.py` L31–54、`layered.py` L18–95：`listings()` = `name — description`、`load/unload/loaded_texts`）。
- **落点**：`core/skills/loader.py` 平移旧版受限 key:value 解析并**扩展**解析 `triggers/toolsAllowlist`（仍不引入 YAML 依赖），body 口径不变；agent 工具（load/unload）只消费 name/description/body，面板端点消费全量字段。层级：user（`~/.delta-lg/skills`）< project（`<root>/.delta-lg/skills`），同名项目级覆盖用户级；builtin 层恒空。

### A0.10 Vue 构建产物对接验证方式（QA 验收方案）

1. **fixture 来源**：TS 版 `packages/web/dist/`（现成构建产物，assets 带 `.gz` 预压缩版本）。经 `scripts/fetch_web_dist.py` 拷贝到 `tests/fixtures/web_dist/`（**dist 本体不入库**：脚本 + `.gitignore` 条目双重防护；本目录当前非 git 仓库，该约定为未来 git 化预留）。
2. **验收 = HTTP 级指纹测试（无头，不依赖浏览器）**：`tests/e2e/host/test_web_contract.py` 用 httpx（ASGITransport + 真端口两种模式）按 **Vue 前端实际会发出的请求序**实测：
   - `GET /` → 200 `text/html` 且 body 含 `/assets/index-*.js`；`GET /assets/index-*.js` → 200 `text/javascript`；带 `Accept-Encoding: gzip` 时命中 `.gz`（`content-encoding: gzip`，对齐 static-host.ts L36–44）；SPA fallback：`GET /sessions/xyz` → index.html。
   - boot 序：`GET /api/projects?session_kind=chat` → `POST /api/projects` → `GET /api/projects/:id/sessions?limit=50&kind=chat` → `GET /api/running-sessions` → `GET /api/trash`（workspace.ts L50–165 的真实调用序）。
   - 聊天序（FakeProvider scripted 剧本）：`POST /api/projects/:id/sessions` → `POST .../messages`（202）→ SSE 收到首帧 `state{running:true}` → `text_delta*` / `tool_call_start{call.argsJson}` / `tool_result{result.content}` → `done{usage}` → `state{running:false}`；高危工具路径 → `confirm_request{request}` → `POST /confirm{requestId,decision:{kind:'allow'}}` → `tool_result` 继续流（chat.ts L206–475 的消费字段逐个断言）。
   - 浏览器级人工验收列为可选（主理人本机手测一轮），**不作为门禁**——指纹测试已覆盖全部线上形状。

---

## A1. 实现方案 + 框架选型

### A1.1 核心难点与对策

| # | 难点 | 对策 |
|---|------|------|
| M1 | TS 线上事件 ≠ 本版 core 事件（A0.5 的 16 项差异） | **host/wire.py 单点整形层**：消费 `AgentService.send/continue_run` 的 11 类内部事件流 → 产出 TS HubEvent dict；core 零改动（红线 1 不破）。所有框架/协议映射集中在 host，与「桥接层单点」同纪律 |
| M2 | 确认流从 CLI 同步循环变为 HTTP 异步回填 | **host/hub.py SessionHub**：运行任务表（session_id→asyncio.Task）、pending confirm/ask 注册表、订阅者表；全量应答后合成 `Command(resume=...)` 一次 resume；abort → 全拒绝 fail-safe 收尾；202 + 409 并发门禁 |
| M3 | ask_user 在 Web 是「事件 + /answer 回填」，core 侧是 `ctx.ask_user` responder | core 注入点已就绪（`tools/base.py` L24 AskUserResponder；headless 传 None 走 D-3 fail）。host 提供 Future-based responder：`ask_user` HubEvent → Future → `/answer` set_result；abort/超时 → Future.cancel → 工具 fail |
| M4 | 记忆/Skills 的会话级运行时状态（已加载集合、召回注入）在图节点内消费 | **运行时对象不入 state**（红线 4）：新增 `core/runtime/session_runtime.py` 按 session_id 持有 `SkillState`（内存态，进程重启后已加载集合丢失——与旧版一致，文档明示）；llm 节点经 builder 闭包读取 `skill_listings/loaded_skills`；`turn==1` 时按最新 user 消息召回记忆注入 `memory_entries`（对齐旧版「run 前召回一次」，`delta-agent-python/.../engine/react.py` L84/L267） |
| M5 | 会话库缺 Web 协议所需查询（分页/seq 行/trash/runs/标题检索） | store 扩展（不改已有方法签名）：`list_message_rows`（seq+created_at）/`list_sessions_page`（updated_at\|id 游标）/`list_trash`/`hard_delete`/`restore_*`/`count_sessions`；messages_fts 迁移 v5 + `session/search.py` 平移旧版（FTS5 trigram + CJK→LIKE 兜底 + semantic 占位） |
| M6 | Vue 全量页面消费 ~70 端点，本版只交付核心域 | **三档处置**（A0.3 表）：核心域实现 / boot 依赖 stub（空集合，UI 静默）/ 边缘面板 501 降级。stub 端点以「空但形状正确」为验收（如 `/api/experts` → `{experts:[],errors:[]}`），避免前端 boot 抛错 |
| M7 | core 禁 print/stdio 红线 vs host 服务进程 | **红线 8 不放宽**：core 内仍禁 print/stdin/stdout；host 是独立进程层，uvicorn/access 日志归 host（logging stderr），serve 命令的 `print` 启动横幅在 CLI 层（CLI 本就是 print 合法层）。依赖方向修订：`cli → host → core → shared`（serve 命令薄封装 host.create_app） |
| M8 | SSE 断线重连/心跳/多客户端 | 逐字节对齐 A0.3 SSE 行；`asyncio.Queue` per subscriber + 15s 心跳 task + finally 退订；无 Last-Event-ID 补发（Vue 靠 done 后增量拉取自愈，A0.3 已核实） |

### A1.2 框架选型

| 选择 | 理由 |
|------|------|
| **FastAPI `>=0.115` + `uvicorn[standard] >=0.34`**（锁 minor，`uv.lock` 固定） | ① async 原生，与 core 全 async 栈（aiosqlite/langgraph astream）同循环零摩擦；② pydantic v2 与 shared 同源，wire DTO 直接复用 CamelModel 风格建模；③ 路由声明式、依赖注入（Depends）承载 service/hub 单例；④ 设计文档 §6 原注「不引入 fastapi/uvicorn（M4）」——M4 即引入时点，属按计划解锁（需回写设计文档，见 B3-12） |
| **SSE 用 `StreamingResponse` 手写帧**（不引入 sse-starlette） | 帧格式必须逐字节对齐 TS（`data: <json>\n\n`、`: ping\n\n`、首帧 state）；sse-starlette 的 ping/payload 封装反而要对抗其默认行为，手写 ≈60 行更可控 |
| **不用 WebSocket**（除关闭 `/ws/terminal` 升级） | TS 只有终端用 WS，本版不做终端 |
| 不引入：redis/socket.io/CORS 中间件/鉴权库 | 同源相对路径 + 回环监听 + TS CLI serve 同款无鉴权 |

### A1.3 组合方式：复用 vs 新建

| 组件 | 处置 | 说明 |
|------|------|------|
| `AgentService.send/continue_run/resume_pending` + 落库管线 | **完全复用** | host 只消费其事件流；`_persisting` 的落库时序（tool_result 前 flush assistant 行）照常生效 |
| 11 类 AgentEvent / CamelModel | **完全复用** | core 内不变；wire 整形在 host |
| 11 内置工具 / 权限三档 / 沙箱 / 图 / 模式子图 | **完全复用** | host 经 `runtime.py` 装配同款（Provider 解析链、registry、checkpointer） |
| 旧版 memory/{store,l1,l2,l3}、skills/{loader,layered}、session/search.py | **平移口径重写**（P1-05/06/07 拍板） | 评分公式 / 配额淘汰 / 两阶段加载 / FTS5+LIKE 逐项对齐；目录名换 `.delta-lg` |
| 旧版 replay `split_tasks`/渲染 | **平移** | `core/session/runs.py` 承载切分（host 与 CLI replay 共用）；CLI 渲染重写为 delta-lg 版 |
| TS getRuns/getRunTimeline | **平移逻辑** | 落 `core/session/runs.py`（host DTO 与 CLI 共用切分，形状各自映射） |
| TS 静态托管 | **平移** | `host/static.py`：MIME 表 + `.gz` 预压缩命中 + SPA fallback + 路径逃逸防护（TS 的 `startsWith(resolve(webDistDir))` 判定等价实现） |

---

## A2. 文件列表（相对路径，【新增】/【修改】）

```
packages/host/
├── pyproject.toml                              【修改】dependencies += fastapi / uvicorn[standard]
└── src/delta_agent_langgraph_host/
    ├── __init__.py                             【新增】
    ├── app.py                                  【新增】create_app(deps) + 路由注册 + 错误形状 {"error"} + 404/501 降级表
    ├── deps.py                                 【新增】HostDeps：service/hub/runtime 装配（Provider 解析链复用 cli/runtime.py 口径）
    ├── dto.py                                  【新增】wire DTO：ProjectRow/SessionRow/ChatMessage(摘要化)/SessionPage/MessagePage/
    │                                                    RunSummary/RunTimeline/MemoryItem/SkillDetailView/TrashItem + 映射函数
    ├── wire.py                                 【新增】WireAdapter：AgentEvent → TS HubEvent（A0.5 表 16 规则 + ms 簿记 + turn_start 合成）
    ├── hub.py                                  【新增】SessionHub：运行任务表 / subscribers / pending confirms/asks / abort / pause / running-sessions
    ├── sse.py                                  【新增】SseChannel：per-subscriber Queue + 首帧 state + 15s ping + finally 退订
    ├── static.py                               【新增】SPA 静态托管（MIME + .gz + fallback + 逃逸防护）
    └── routes/
        ├── __init__.py                         【新增】register_all(app, deps)（含降级 501 表）
        ├── projects.py                         【新增】A0.3 项目组
        ├── sessions.py                         【新增】会话 CRUD/meta/messages/permission/delete
        ├── session_actions.py                  【新增】send/abort/pause/confirm/answer/events(SSE)/runs/running-sessions
        ├── search.py                           【新增】/api/search、/api/search/messages
        ├── memory.py                           【新增】A0.3 记忆组
        ├── skills.py                           【新增】A0.3 skills 组（detail/save/delete）
        └── system.py                           【新增】/api/tools、/api/status、/api/plugins、/api/experts、/api/external-agents、
                                                         trash 组、usage/budget stub、501 降级表

packages/cli/src/delta_agent_langgraph_cli/
├── main.py                                     【修改】注册 serve 命令
├── runtime.py                                  【修改】装配函数抽出供 host 复用（build_service：provider 链/registry/checkpointer/MCP 装配）
├── pyproject.toml                              【修改】dependencies += delta-agent-langgraph-host（方向修订：cli → host → core）
└── commands/
    ├── serve.py                                【新增】delta-lg serve --port 8108 --web-dist <dir> --db <path>（127.0.0.1 绑定、
    │                                                    dist 候选链 --web-dist > ./web-dist，uvicorn.run；SIGINT/SIGTERM 收尾）
    └── replay.py                               【新增】delta-lg replay <session_id> [--project]（切分口径 core/session/runs.py，
                                                         渲染平移旧版：任务分段 + assistant/tool 行；退出码 0/1）

packages/core/src/delta_agent_langgraph_core/
├── memory/
│   ├── __init__.py                             【新增】
│   ├── store.py                                【新增】MemoryEntry/MemoryStore（save 去重→配额→淘汰 / recall 评分 / top；平移旧版
│   │                                                    store.py L31–229 口径，含 USER_SCOPE/__user__、DEFAULT_QUOTA=200）
│   ├── l1.py                                   【新增】Layer1Memory（USER_SCOPE 用户级长期事实）
│   ├── l2.py                                   【新增】Layer2Memory（项目 scope 动态记忆）
│   └── l3.py                                   【新增】Layer3Memory（项目级记忆）
├── skills/
│   ├── __init__.py                             【新增】
│   ├── loader.py                               【新增】SkillDef/parse_skill_md/discover_skills（frontmatter 扩展 triggers/toolsAllowlist）
│   └── layered.py                              【新增】SkillState（三层覆盖合并 + listings/load/unload/loaded_texts）
├── session/
│   ├── migrations.py                           【修改】v4 memories 表 + v5 messages_fts（trigram）+ triggers
│   ├── store.py                                【修改】list_message_rows / list_sessions_page(cursor) / count_sessions /
    │                                                    search_sessions_by_title / list_trash / restore / hard_delete / get_message_by_seq
│   ├── search.py                               【新增】SearchService（FTS5 trigram + CJK→LIKE 兜底 + semantic 占位；平移旧版 search.py）
│   └── runs.py                                 【新增】split_task_rows / build_run_summaries / build_run_timeline（A0.7 口径）
├── runtime/
│   ├── session_runtime.py                      【新增】SessionRuntime：per-session SkillState + MemoryStore 句柄注册表（运行时对象，
│   │                                                    不入 state；进程重启已加载集合丢失——与旧版一致，文档明示）
│   └── runner.py                               【修改】build_react_graph/build_mode_graph 透传 memory_provider/skill_provider 闭包
├── graph/
│   ├── builder.py                              【修改】新增可选 memory_provider/skill_provider 参数（缺省 None = M3 行为不变）
│   └── nodes/
│       ├── llm.py                              【修改】PromptContext 填充 skill_listings/loaded_skills/memory_entries（turn==1 召回，
│       │                                                query = 工作集最新 user 消息；格式 `[{layer}] {content}` 对齐旧版 react.py L269）
│       └── tools.py                            【修改】ToolContext 注入 memory/skills（新工具执行依赖）
├── tools/
│   ├── base.py                                 【修改】ToolContext 增 memory: Any|None / skills: Any|None 字段
│   └── builtin/
│       ├── __init__.py                         【修改】注册 15 工具（11 + 4）
│       ├── save_memory.py                      【新增】schema/output 逐字对齐旧版（A0.11）
│       ├── recall_memory.py                    【新增】同上
│       ├── load_skill.py                       【新增】同上
│       └── unload_skill.py                     【新增】同上
└── prompts/layers.py                           【不改】L5/L6 注入点已就绪（skill_listings/loaded_skills/memory_entries）；
                                                         L4 工具清单快照随 15 工具重审（B3-9）

scripts/
└── fetch_web_dist.py                           【新增】从 TS 版 packages/web/dist 拷贝到 tests/fixtures/web_dist/（缺源时报错退出）

tests/
├── fixtures/web_dist/.gitkeep                  【新增】+ .gitignore 条目（dist 本体不入库）
├── unit/memory/__init__.py + test_store.py     【新增】save 去重/配额淘汰/评分召回/recalc access_count
├── unit/skills/__init__.py + test_loader_layered.py 【新增】frontmatter 解析/双层覆盖/load·unload/listings
├── unit/session/test_search.py                 【新增】FTS 通道/CJK LIKE 兜底/FTS 缺表降级/semantic 占位
├── unit/session/test_store_pages.py            【新增】消息分页 before/after 游标/会话游标分页/trash/hard delete
├── unit/session/test_runs.py                   【新增】切分/summary/timeline 口径
├── unit/tools/test_memory_skill_tools.py       【新增】4 新工具 schema/输出快照（复用 T03 快照模式）+ 档位断言
├── unit/graph/test_llm_injection.py            【新增】turn==1 召回注入/skill listings 注入/M3 行为不回归
├── unit/host/__init__.py
├── unit/host/test_wire.py                      【新增】A0.5 表 16 规则逐条单测（含 ms 簿记/turn_start/budget 拆分/agent 丢弃）
├── unit/host/test_dto.py                       【新增】wire DTO 映射/摘要化 4000/1200/cursor
├── unit/host/test_hub.py                       【新增】pending confirm 全量应答 resume/abort 全拒绝/ask Future/409 门禁
├── unit/host/test_static_sse.py                【新增】SPA/.gz/fallback/SSE 首帧+心跳帧
└── e2e/
    ├── host/test_web_contract.py               【新增】A0.10 指纹验收（boot 序/聊天序/确认序/检索/记忆/skills）
    └── cli/test_replay.py                      【新增】replay 时间线渲染 + 退出码

docs/
├── tasks-t10-m4.md                             本文档
└── spike-langgraph-api.md                      【修改】M4 spike 小节 (n)(o)（见 T10-1 验收）
```

### A0.11 四个新工具契约（旧版逐字对齐，快照测试基准）

来源：`delta-agent-python/packages/core/src/delta_agent_core/tools/builtin/{save_memory,recall_memory,load_skill,unload_skill}.py`（全文已核实）：

| 工具 | schema（required） | danger | 成功输出 | 失败输出 |
|---|---|---|---|---|
| `save_memory` | `{content(str), keywords(str[])?, layer(enum user/project/dynamic)?}` | safe | `已保存（{layer}，id={id[:8]}）：{content}` | content 空 → `content 不能为空`；未接入 → `记忆存储未接入当前会话` |
| `recall_memory` | `{query(str), limit(int)?}` | safe | `- [{layer}] {content}` 逐条 / `（无匹配记忆）` | query 空 → `query 不能为空`；limit 非法 → `limit 必须是正整数` |
| `load_skill` | `{name(str)}` | safe | skill body 全文 | `未知 Skill: {name}` / `Skills 未接入当前会话` |
| `unload_skill` | `{name(str)}` | safe | `已卸载 Skill: {name}` | `Skill 未加载: {name}` |

---

## A3. 数据结构和接口（类图）

```mermaid
classDiagram
    direction LR

    %% ===== host：装配与传输 =====
    class HostDeps {
        +service: AgentService
        +hub: SessionHub
        +runtime: SessionRuntime
        +web_dist_dir: Path?
        +create(model, registry, limits, assembler, compressor, checkpointer) HostDeps
    }
    class App {
        <<FastAPI>>
        +create_app(deps) FastAPI
        -register_all(routes)
        -error_shape(e) dict  %% {"error": msg}
        -degrade_501(table)
    }
    class SessionHub {
        -tasks: dict~str, asyncio.Task~
        -subscribers: dict~str, set~SseClient~
        -pending_confirms: dict~str, PendingConfirm~
        -pending_asks: dict~str, AskFuture~
        -confirm_counts: dict~str, int~
        +send(session_id, input)  %% 202 后台 task
        +abort(session_id) bool
        +pause(session_id) bool
        +confirm(session_id, request_id, decision) bool
        +answer(session_id, request_id, answer) bool
        +is_running / is_paused(session_id) bool
        +subscribe(session_id) AsyncIterator
        +publish(session_id, hub_event) void
        -drain_and_resume(session_id) void  %% 全量应答 → Command(resume)
    }
    class PendingConfirm {
        +request_id: str
        +index: int
        +tool: str
        +decision: ConfirmDecision?
    }
    class WireAdapter {
        -call_book: dict~str, dict~  %% callId→{name,call,t0}
        -last_turn: int?
        +translate(events) AsyncIterator~dict~  %% AgentEvent → TS HubEvent
        -map_tool_call(call) dict  %% arguments→argsJson(+args)
        -map_budget_warning(ev) list~dict~  %% → budget_alert(+exhausted)
    }
    class SseChannel {
        -queue: asyncio.Queue
        +push(hub_event) void
        +stream() AsyncIterator~str~  %% data: json\n\n + : ping
    }
    class StaticHost {
        +try_serve(web_dist_dir, path, accept_encoding) Response?
        -mime(ext) str
    }
    class HostDto {
        <<静态映射助手>>
        +session_row(row) dict
        +project_row(row, count) dict
        +chat_message(seq, message, summarize) dict
        +run_summary / run_timeline(rows) dict
        +memory_item(entry) dict
        +skill_view(def, layer, dir) dict
    }
    App --> HostDeps : Depends
    App --> StaticHost
    SessionHub *-- PendingConfirm
    SessionHub --> WireAdapter : send 流整形
    SessionHub --> SseChannel : publish
    SessionHub ..> AgentService : send/continue_run
    routes --> SessionHub
    routes --> HostDto

    %% ===== core：M4 增量 =====
    class MemoryStore {
        -conn: aiosqlite.Connection
        +quota: int = 200
        +save(project_id, layer, content, keywords?) MemoryEntry
        +recall(query, project_id?, layers?, limit=5) list~MemoryEntry~
        +top(project_id?, limit=5) list~MemoryEntry~
        -find_duplicate / -evict_over_quota
    }
    class MemoryEntry {
        <<pydantic>>
        +id / project_id / layer / content
        +keywords: list~str~ / score: float
        +access_count / last_accessed_at / created_at / updated_at
    }
    class Layer1Memory { +save_fact / +recall } 
    class Layer2Memory { +write / +recall }
    class Layer3Memory { +save_note / +recall }
    class SkillState {
        -_skills: dict~str, SkillDef~
        -_loaded: dict~str, SkillDef~
        +names / +listings
        +load(name) str
        +unload(name) str
        +loaded_texts() list~str~
    }
    class SkillDef {
        <<frozen dataclass>>
        +name / description / body
        +triggers: list~str~ / tools_allowlist: list~str~
        +path: Path / source: str  %% user|project
    }
    class SearchService {
        -conn / -_fts_available
        +search(query, project_id?, limit=20) list~SearchHit~
        +semantic(query) tuple  %% 占位 ([], True)
    }
    class SessionRuntime {
        -_skills: dict~str, SkillState~
        -_memory: dict~str, MemoryStore~
        +skill_state(session_id, project_root) SkillState
        +memory(session_id) MemoryStore
    }
    class SearchHit {
        +session_id / seq / role / content / created_at
    }
    MemoryStore --> MemoryEntry : 产出
    Layer1Memory --> MemoryStore : USER_SCOPE/l1
    Layer2Memory --> MemoryStore : project/l2
    Layer3Memory --> MemoryStore : project/l3
    SessionRuntime o-- SkillState
    SessionRuntime o-- MemoryStore
    SearchService --> SearchHit

    %% ===== 工具 / 注入 =====
    class ToolContext {
        +memory: Any? = None   %% M4 新增
        +skills: Any? = None   %% M4 新增
        +ask_user / confirm / todos / abort …
    }
    class MemorySkillTools {
        <<save_memory recall_memory load_skill unload_skill>>
        +danger = "safe"
        +execute(args, ctx) ToolResult
    }
    class LlmNode {
        +PromptContext(skill_listings, loaded_skills, memory_entries)  %% turn==1 召回
    }
    MemorySkillTools --> MemoryStore : save/recall
    MemorySkillTools --> SkillState : load/unload
    LlmNode ..> SessionRuntime : 闭包读取
    ToolContext ..> MemorySkillTools : ctx.memory/ctx.skills
```

---

## A4. 程序调用流程（时序图）

### A4.1 Web 主路径：发消息 → SSE 流 → 确认 POST → resume

```mermaid
sequenceDiagram
    autonumber
    participant V as Vue(dist)
    participant API as host routes(FastAPI)
    participant HUB as SessionHub
    participant AD as WireAdapter
    participant SSE as SseChannel
    participant SVC as AgentService
    participant G as LangGraph(confirm 节点 interrupt)
    participant DB as agent.db

    V->>API: POST /api/sessions/:id/messages {input}
    API->>HUB: send(session_id, input)
    HUB-->>API: 202 {ok:true, running:true}（运行中 → 409）
    HUB->>SSE: publish state{running:true, paused:false}
    HUB->>SVC: 起后台 task：service.send(session_id, text)
    SVC->>DB: append(user) → hydrate → astream
    loop 事件流（FakeProvider 或真实 Provider）
        SVC-->>AD: AgentEvent(11 类内部事件 + 实时落库管线照常)
        AD->>HUB: TS HubEvent（text_delta/tool_call_start/tool_result/budget_alert/…）
        HUB->>SSE: data: {…}\n\n（每订阅者独立队列）
        SSE-->>V: 流式事件（Vue chat store 消费）
    end
    G->>AD: interrupt(requests=[ConfirmRequest r1..rk])
    AD->>HUB: confirm_request×k（去 turn）+ 登记 pending_confirms[r1..rk]，count=k
    HUB->>SSE: confirm_request {request}
    Note over HUB: 流此段自然结束（astream 因 interrupt 停止）；task 保持 running（等确认）
    V->>API: POST /confirm {requestId:"r1", decision:{kind:"allow"}}
    API->>HUB: confirm(...) → pending_confirms[r1].decision=allow
    Note over HUB: r1..rk 全部有答案 → 一次性 resume
    HUB->>SVC: continue_run(session_id, Command(resume=[ConfirmResult…按 index 排序]))
    SVC->>G: astream(Command(resume=[...]), 同 config)
    G-->>AD: tools 执行 → tool_result → llm → … → usage_summary → done
    AD->>HUB: wire 事件（usage_summary→usage、done{usage}）
    HUB->>SSE: … → done → state{running:false}
    SSE-->>V: Vue 收 done → after=lastSeq 增量拉取落库消息（chat.ts L448）
```

### A4.2 SSE 连入 / ask_user 回填 / abort

```mermaid
sequenceDiagram
    autonumber
    participant V as Vue(EventSource)
    participant API as GET /api/sessions/:id/events
    participant HUB as SessionHub
    participant T as tools 节点(ask_user)

    V->>API: EventSource 连入
    API->>HUB: subscribe(session_id)
    API-->>V: 首帧 data: {"type":"state","running":hub.isRunning,"paused":hub.isPaused}
    loop 每 15s
        API-->>V: ": ping\n\n"
    end
    Note over V: 断线 → EventSource 自动重连 → 重新首帧（无补发，A0.3）

    alt ask_user
        T->>HUB: ctx.ask_user(question, options)（host responder）
        HUB->>HUB: pending_asks[id] = Future；publish ask_user{requestId,question,options}
        HUB-->>V: ask_user 事件
        V->>API: POST /answer {requestId, answer}
        API->>HUB: answer(...) → Future.set_result(answer)
        HUB-->>T: 返回 answer → Observation 回喂
    else abort
        V->>API: POST /abort
        API->>HUB: abort() → task.cancel()
        HUB->>HUB: pending_confirms 全拒绝 → Command(resume=[rejected…])（若在 interrupt 窗口）
        HUB->>HUB: pending_asks Future.cancel → 工具收 fail
        HUB-->>V: 取消终止序列（text_delta/usage_summary/done，桥接合成）+ state{running:false}
    end
```

---

## A5. Anything UNCLEAR（待明确事项 + 建议默认值）

| # | 事项 | 矛盾/风险 | 建议默认值 |
|---|------|-----------|-----------|
| 1 | **pause 语义**：TS PASI-9 = 中止本轮 + status=paused，发消息恢复 | 本版无 pause 节点级语义 | 实现「abort + sessions.status='paused' + state{running:false,paused:true}」，send 时 status 恢复 active（与 UI 交互完全兼容）；若主理人要求精确复刻 TS 引擎暂停点，需 M5+ 检查点暂停语义（不建议本期做） |
| 2 | **ask_user 等待超时**：TS 有 watchdog 看护决策等待 | 无超时会话永久 running | 默认 **600s 超时** → Future.cancel → 工具收 `ask_user failed: 等待回答超时`，运行自然收尾；常量可 env `DELTA_LG_ASK_TIMEOUT_S` 覆盖 |
| 3 | **budget_alert.usedCostPct**：本版 Usage 无 cost（恒 0.0），TS 按 cost_pct 告警 | 数值语义缺失 | 恒 0.0（文案只展示 token 百分比触发态）；若 M5 引入计费再回填 |
| 4 | **/api/usage/summary**：侧栏 + RunStatusBar 消费（今日用量） | 本期未列入 F20–F23 | **P1 实现**（usage 表按日聚合，结构对齐 client.ts L395–401）；超时则 stub 全零结构（消费方降级显示 0） |
| 5 | **/api/mcp**：LG 已有同结构 mcp.json | 低成本可真实现 | P1 可选（GET/PUT 映射 `ConfigDirs` mcp.json）；默认 501 降级 |
| 6 | **记忆 approve/reject**：TS 面板有 pending 审批流（自动提炼产物） | 本版无提炼管线，全部 confirmed | approve=no-op `{ok:true}`；reject=软删（进 memory trash，可 restore）；batch 同口径 |
| 7 | **skills triggers/toolsAllowlist**：TS SKILL.md frontmatter 扩展键 | 旧版 agent 口径只解析 name/description | loader 解析全部键（面板编辑需要）；agent 侧 SkillState 仅消费 name/description/body，行为与旧版逐字一致 |
| 8 | **done.subagents**：TS 标注子代理数 | 本版 react 无子代理；mode 图有 worker | mode 图收尾附 `subagents = worker 执行数`，react 不带该字段 |
| 9 | **鉴权**：TS CLI serve 无鉴权、桌面宿主 x-delta-auth | 本版纯本地 | 不鉴权 + 仅绑定 127.0.0.1；预留 env `DELTA_LG_AUTH_TOKEN`（设置后对 /api/* 校验 `x-delta-auth`/?auth=，实现 ≈20 行，本期不默认开启） |

---

## Part B：任务分解

## B1. 依赖包列表

**新增第三方依赖（host/cli 两包 + dev 组）**：

| 包 | 约束 | 所属 | 说明 |
|----|------|------|------|
| `fastapi` | `>=0.115,<0.116` | host | Web 框架（pydantic v2 同源；锁 minor，uv.lock 固定） |
| `uvicorn[standard]` | `>=0.34,<0.35` | host | ASGI 服务器（serve 命令 `uvicorn.run`） |
| `delta-agent-langgraph-host` | workspace | cli | serve 命令薄封装（**依赖方向修订：cli → host → core → shared**） |

**dev 组**：`delta-agent-langgraph-host` 加入 dev 依赖 + 根 pyproject `pythonpath` 增 `packages/host/src`。其余（httpx 已有，测试经 `httpx.ASGITransport`/真端口均可）**零新增**。`aiosqlite` 的 FTS5 为 SQLite 编译期能力（macOS/Windows 官方 Python 均内置），无新包。

**不引入**：sse-starlette、websockets、python-multipart、CORS/鉴权库。

## B2. 任务列表（按实现顺序，5 个任务）

> 粒度：每任务 ≥3 文件；T10-1 为「host 基础设施 + 契约基座」（含 spike）；T10-2/T10-3 相互独立可并行。

### T10-1 M4 基础设施：host 包骨架 + 静态托管 + SSE 通道 + serve 命令 + 对接 spike

- **涉及文件**：
  - `packages/host/pyproject.toml`【修改】、`packages/host/src/delta_agent_langgraph_host/{__init__,app,deps,static,sse}.py`【新增】
  - `packages/cli/pyproject.toml`【修改】、`packages/cli/src/delta_agent_langgraph_cli/{main,runtime}.py`【修改】、`packages/cli/src/delta_agent_langgraph_cli/commands/serve.py`【新增】
  - 根 `pyproject.toml`【修改：dev 组 + pythonpath】、`scripts/fetch_web_dist.py`【新增】、`.gitignore`【新增/修改】、`tests/fixtures/web_dist/.gitkeep`【新增】
  - `tests/unit/host/{__init__,test_static_sse}.py`【新增】、`tests/unit/host/test_app_boot.py`【新增】
  - `docs/spike-langgraph-api.md`【修改】
- **依赖**：无（T09 已交付）
- **优先级**：P0
- **验收标准**：
  1. `uv sync` 通过（新增 fastapi/uvicorn 落 uv.lock）；`delta-lg serve --port 8108` 可启动：仅绑定 127.0.0.1，启动横幅对齐 TS 口径（`http://127.0.0.1:8108` + 静态资源路径或「未发现构建产物」提示）；SIGINT/SIGTERM 优雅收尾（关 service/hub）。
  2. `create_app(deps)` 装配：`GET /api/status` 返回 stub `{cron:{running:false,mode:'off'}}`；未登记 /api 路由 → 404 `{"error":"not found"}`（错误形状统一）；静态托管：`GET /` → index.html、`/assets/*` 命中（Accept-Encoding gzip 时优先 `.gz` + `content-encoding: gzip` + `vary`）、SPA fallback 非 API 路径 → index.html、`../` 逃逸拒绝（对齐 static-host.ts L21–59）。
  3. SSE 通道单测：连入即首帧 `{"type":"state",…}`；publish 逐帧 `data: <json>\n\n`；15s 心跳 `: ping\n\n`（时钟可注入）；客户端断开 finally 退订无泄漏。
  4. **Spike (n) SSE 重连行为**（核实写入 spike 文档）：Vue EventSource 重连 → 新连接重新收首帧 state，无 Last-Event-ID 补发；UI 自愈靠 done 后 `after=lastSeq` 增量拉取（证据：`web/src/api/sse.ts` L8–18、`stores/chat.ts` L448–456）。**Spike (o) 请求指纹清单**：从 client.ts/stores 提取 boot+chat 全部必答端点清单落 `docs/tasks-t10-m4.md` A0.3（本文档已附，核对无遗漏即可）。
  5. `scripts/fetch_web_dist.py`：源存在 → 拷贝 dist 到 `tests/fixtures/web_dist/`（含 .gz）；源缺失 → 非零退出并提示；dist 本体被 .gitignore 覆盖。
  6. `uv run pytest` 全绿、`ruff check` 全绿；红线核对：core 无任何改动。

### T10-2 core 记忆 + Skills + 4 工具 + 图注入链

- **涉及文件**：
  - `packages/core/src/delta_agent_langgraph_core/memory/{__init__,store,l1,l2,l3}.py`【新增】
  - `packages/core/src/delta_agent_langgraph_core/skills/{__init__,loader,layered}.py`【新增】
  - `packages/core/src/delta_agent_langgraph_core/session/migrations.py`【修改：v4 memories】
  - `packages/core/src/delta_agent_langgraph_core/tools/{base.py,builtin/__init__.py}`【修改】、`tools/builtin/{save_memory,recall_memory,load_skill,unload_skill}.py`【新增】
  - `packages/core/src/delta_agent_langgraph_core/runtime/session_runtime.py`【新增】、`runtime/runner.py`【修改】、`graph/builder.py`【修改】、`graph/nodes/{llm,tools}.py`【修改】
  - `tests/unit/memory/`、`tests/unit/skills/`、`tests/unit/tools/test_memory_skill_tools.py`、`tests/unit/graph/test_llm_injection.py`【新增】、`tests/unit/prompts/` 既有快照【修改：L4 15 工具重审】
- **依赖**：无（可与 T10-1/T10-3 并行）
- **优先级**：P0
- **验收标准**：
  1. **记忆**（P1-05 口径对齐旧版 `memory/store.py`）：memories 表 v4（列结构 id/project_id/layer/content/keywords_json/score/access_count/last_accessed_at/created_at/updated_at/deleted_at）；save 去重（同 scope+layer 归一化内容相同 → UPDATE 合并 keywords）、配额 200 淘汰（score ASC, updated_at ASC）、recall 评分 = 命中词数 + `1/(1+age_days)` + access_count×0.1、召回副作用（access_count+1/last_accessed_at/score 落库）、`top()` 无查询注入口径、L1=USER_SCOPE(`__user__`)/L2=项目 dynamic/L3=项目 note；隔离 HOME 断言只触碰 `~/.delta-lg/`。
  2. **Skills**（P1-06 口径对齐旧版 `skills/{loader,layered}.py`）：`~/.delta-lg/skills` 与 `<root>/.delta-lg/skills` 双层发现、frontmatter 受限解析（name/description + 扩展 triggers/toolsAllowlist，不引入 YAML）、同名项目级覆盖用户级、`listings()`=`name — description`、load/unload/loaded_texts、未知名 `未知 Skill: x` / 未加载 `Skill 未加载: x`；单目录损坏跳过不中断。
  3. **四工具逐字对齐旧版**（A0.11 表）：工具名/参数 schema/danger=safe/成功与失败输出快照测试（复用 T03 快照模式）；未接入（ctx.memory=None/ctx.skills=None）fail 文案逐字一致；registry 15 工具注册后 `to_langchain_tools()` 名称/描述/schema 一致；**MCP 未登记工具按 exec 档口径不回退**（T07 既有测试回归通过）；11 内置工具既有快照不回退。
  4. **注入链**：`build_react_graph(..., memory_provider=None, skill_provider=None)` 缺省参数下 M3 行为完全不变（既有测试回归）；注入后 llm 节点 PromptContext 填充 `skill_listings/loaded_skills`（每轮）与 `memory_entries`（仅 `turn==1`，query = 工作集最新 user 消息，格式 `[{layer}] {content}`）；tools 节点 ToolContext 携带 memory/skills；`save_memory → 下一轮 load/recall` 全链路单测（FakeProvider + 临时 skills 目录）。
  5. 运行时对象不入 state：SessionRuntime/SkillState/MemoryStore 均为闭包注入（代码审查项 + `AgentState` 序列化测试不回归）。
  6. `uv run pytest` 全绿、`ruff` 全绿。

### T10-3 core 会话检索 + 会话库分页/runs 扩展 + CLI replay

- **涉及文件**：
  - `packages/core/src/delta_agent_langgraph_core/session/migrations.py`【修改：v5 messages_fts】、`session/search.py`【新增】、`session/store.py`【修改】、`session/runs.py`【新增】
  - `packages/cli/src/delta_agent_langgraph_cli/{main,commands/replay}.py`（replay 新增、main 注册）
  - `tests/unit/session/{test_search,test_store_pages,test_runs}.py`、`tests/e2e/cli/test_replay.py`【新增】
- **依赖**：无（可与 T10-1/T10-2 并行；replay 依赖 store 扩展同任务内交付）
- **优先级**：P0
- **验收标准**：
  1. **检索**（P1-07 口径对齐旧版 `session/search.py`）：v5 建 `messages_fts`（trigram，rowid 对齐 messages.id，迁移幂等）；无 CJK 查询走 FTS MATCH（tokens 引号拼接、MATCH 异常回落 LIKE）；含 CJK 走 LIKE（ESCAPE `\\`，`%_` 转义）；FTS 表缺失全量 LIKE；`semantic()` 返回 `([], True)` 占位；结果按 created_at DESC, seq DESC limit N；`deleted_at` 会话过滤。
  2. **store 扩展**：`list_message_rows`（seq/role/content_json/created_at）、`get_message_by_seq`、消息分页查询（limit/before(seq)/after(seq) + has_more/next_before）、`list_sessions_page`（updated_at|id 复合游标、kinds 过滤、has_more/next_cursor）、`count_sessions`（session_count 徽标）、标题检索（LIKE，供 /api/search）、`list_trash`/`restore`/`hard_delete`（project/session 两类，硬删项目级联软删会话或按 TS 口径拒绝——取**级联**并写明）。全部不改既有方法签名（既有测试零改动通过）。
  3. **runs/timeline**（A0.7 口径）：`split_task_rows` 按 user 行切分（与旧版 replay `split_tasks` 同口径）；`build_run_summaries` 字段逐一对齐 TS RunSummary（userPreview 前 80 字/messages/toolCalls/afterIndex）；`build_run_timeline` 三类 step + toolCallId 配对 + 配不上自成 `name='tool'` 步骤。
  4. **`delta-lg replay <session_id> [--project]`**：渲染任务分段（Rich：任务分隔线 + user/assistant/tool 行，tool 截 200 字）；会话不存在 → stderr + 退出码 1；`--project` 归属校验失败 → 退出码 1；正常 → 0。隔离 HOME + FakeProvider E2E 先跑 chat 产生会话再 replay 断言分段数与行渲染。
  5. FTS 迁移在「空库」与「v3 历史库」都安全收敛（幂等，既有 migration 测试模式）；`uv run pytest` 全绿、`ruff` 全绿。

### T10-4 host REST/SSE 全量路由 + SessionHub + wire 整形 + DTO

- **涉及文件**：
  - `packages/host/src/delta_agent_langgraph_host/{wire,hub,dto,deps}.py`【新增】、`host/routes/{__init__,projects,sessions,session_actions,search,memory,skills,system}.py`【新增】、`host/app.py`【修改：注册全量路由 + 降级表】
  - `tests/unit/host/{test_wire,test_dto,test_hub}.py`【新增】、`tests/unit/host/test_routes_core.py`【新增】
- **依赖**：T10-1、T10-2、T10-3
- **优先级**：P0
- **验收标准**：
  1. **wire 整形**（A0.5 表 16 规则逐条单测）：arguments→argsJson(+解析 args)、tool_result 的 name/call/ms 簿记回填、budget_warning→budget_alert(0.8/1.0)+budget_exhausted 拆分、usage_summary→usage(cost→costUsd)、error 拍平{message,fatal}、done{usage(,subagents?)}、compact 载荷裁剪、turn_start 合成、agent 字段丢弃；非法 JSON arguments 不炸（args 省略）。
  2. **SessionHub**：send 202/409 门禁（同会话并发 send → 409 `session is running`）；pending confirm 全量应答 → 一次 `Command(resume=[…])` 按 index 排序（k=1/k=2 两用例）；未知 requestId → False（路由层 404 `no pending confirm`）；allow_session 同步 `gateway.allow_session`；abort：运行 task cancel + 未决确认全拒绝恢复 + pending ask Future.cancel；ask Future 600s 超时（可注入时钟）；运行结束 publish `state{running:false}`；`running-sessions` 返回 ids+projects。
  3. **路由**（A0.3 表「实现」档全量）：boot 序端点（projects/trash/running-sessions/sessions 分页）；会话 CRUD/meta/messages 分页（seq 展平 + tool 摘要化 4000/1200 + contentTruncated/contentLength）+ `/:seq/content` 懒加载；PATCH title/model；DELETE 运行中 409；permission GET/PATCH（yolo 无 confirmed → 400，非法 mode → 400，文案对齐）；send 202；abort/pause/confirm/answer；SSE `events`（接 SseChannel）；runs 两端点；search 两端点（MessageHit DTO：messageId=seq、sessionTitle join、snippet、via='fulltext'）；memory 全组（A0.8 映射）；skills 全组（detail 的 layers/availability/shadowing）；tools 清单（15+mcp）。响应形状逐字段对照 client.ts 类型断言（单测用 json schema 字面量比对）。
  4. **降级表**：A0.3「stub/501」档全部落位；stub 端点形状正确（`/api/experts`→`{experts:[],errors:[]}`、`/api/external-agents`→`{agents:[]}`、`/api/plugins`→`{plugins:[],views:[]}`、`/api/sessions/:id/expert`→`{bound:null,missing:false,mode_forced:false}`、`/api/settings/budget`→含 defaults）；501 档返回 `{"error":…}`（能力未装配口径文案）。
  5. **core 红线**：core 包零 print/stdio（ruff + 代码审查）；host 事件整形不反向改 core；`uv run pytest` 全绿、`ruff` 全绿。

### T10-5 M4 集成验收：真实 Vue dist 指纹 E2E + F20–F23 口径回归 + 全量绿

- **涉及文件**：
  - `tests/e2e/host/test_web_contract.py`【新增】（A0.10 全部指纹）
  - `tests/e2e/cli/test_m4_features.py`【新增】（replay/检索/记忆工具 E2E）
  - `README.md`【修改：serve 用法 + web-dist 来源说明】、`docs/tasks-t10-m4.md`【修改：验收结论回填】
- **依赖**：T10-4
- **优先级**：P0
- **验收标准**：
  1. **真实 dist 指纹**（fetch_web_dist.py 预置 fixture；CI 无 dist 时 skip 并标注）：`GET /`/assets/`.gz`/SPA fallback；boot 序 5 端点；聊天序（scripted 剧本）：202 → SSE 首帧 state → text_delta/tool_call_start{argsJson}/tool_result{content} → done{usage} → state{running:false}；确认序（default 档 write_file）：confirm_request{request:{id,tool,args,reason}} → POST /confirm allow → tool_result 续流；ask_user 序：ask_user{requestId,question,options} → POST /answer → 后续 text_delta。**F20–F23 验收逐项**：Web 端可发消息、看流、确认（P1-04）；save_memory/recall_memory 工具经 Web 会话全链路可用且输出对齐旧版（P1-05）；/api/skills 列表 + load_skill/unload_skill 两阶段加载（P1-06）；/api/search/messages FTS5+LIKE 兜底（P1-07）；runs 时间线（P1-08 的 Web 面）+ CLI replay（F-23）。
  2. 退出码/报告口径不回退：`run --json` 三模式 + 退出码 0–5 既有 E2E 全部回归通过。
  3. MVP/M3 回归：350 既有用例零回退（prompts L4 快照重审除外，B3-9 记录）；`uv run pytest` 全绿、`ruff check` 全绿、CI macos+windows 双平台绿（host 测试在 windows 无 dist 时 skip 策略明确）。
  4. 输出「设计文档回写清单」（B3-12 项 + A5 裁决结果）交主理人确认。

## B3. 共享知识（跨文件约定，含与既有红线的衔接）

1. **事件协议（红线 1 补充）**：core 内 11 类 `AgentEvent` 与 camelCase 序列化**不变**；host 的 TS 线上整形是**纯 host 侧适配**，不新增事件类型、不改 shared/events.py。wire 整形只允许存在于 `host/wire.py`（与「桥接层单点」同纪律）；core 事件流向：bridge → service 落库 → host wire。
2. **HTTP 错误形状**：全部错误响应 `{"error": "<message>"}` + 恰当状态码（400 参数非法 / 404 不存在 / 409 运行中冲突 / 500 兜底 / 501 能力未装配）；**不是** `{code,data,message}`（TS 契约如此，client.ts L262 按此解析）。
3. **SSE 帧契约**：`data: <单行 JSON>\n\n`；心跳 `: ping\n\n` 每 15s；首帧恒 `{"type":"state","running":bool(,"paused":bool)?}`；无事件名（`event:` 字段不使用）、无 Last-Event-ID。
4. **端口与监听**：`delta-lg serve` 默认 8108、仅绑定 127.0.0.1、无鉴权（对齐 TS CLI serve 现状）；`--web-dist` 候选链：显式参数 > `./web-dist`（存在 index.html 时）> 无（仅 /api）。
5. **dist 不入库**：TS 版 dist 经 `scripts/fetch_web_dist.py` 拷贝到 `tests/fixtures/web_dist/`；`.gitignore` 覆盖该目录（当前非 git 仓库，约定为 git 化预留）；禁止提交二进制产物。
6. **wire DTO 口径**：SessionRow 固定补 `kind:'chat'`、`role_label/task_id/worktree_path/worktree_branch/expert/expert_type=null`；messages 分页 seq = messages 表 seq、`at` = created_at；ChatMessage.toolCalls 元素为 `{id,name,argsJson}`（arguments 改名）；ToolResult.content = 本版 output。
7. **resume 口径**：`POST /confirm` 决策不直接透传——hub 按 pending 注册表**全量应答后合成一次** `Command(resume=[ConfirmResult...])`（顺序 = interrupt requests 顺序）；单张 POST 永不单独 resume（避免半裁决恢复）。
8. **运行时注入纪律（红线 4 补充）**：SkillState/MemoryStore/Future 等经闭包/SessionRuntime 注入，**不入 state**；skills 已加载集合进程内有效（重启丢失，与旧版一致，README 明示）；记忆召回仅 `turn==1` 执行（对齐旧版 run 前一次）。
9. **快照基线**：4 个新工具快照（schema+输出，A0.11）与 11 内置快照并存；**L4 工具清单提示词快照随 15 工具重审**（有意变更，重审后回写 event/prompt baseline 文档）；事件快照不受影响（wire 层在快照边界之外）。
10. **权限口径**：新 4 工具 danger=safe（三档全放行，对齐旧版）；MCP 未登记工具按 exec 档（T07 口径不回退）；Web PATCH permission 与 CLI `--permission` 写同一 `PermissionState`（随检查点恢复语义不变）。
11. **检索口径**：FTS5 trigram 承接英数、CJK（含 `\u4e00-\u9fff` 任一字符）走 LIKE、FTS 不可用全量 LIKE、semantic 占位恒空（对齐旧版 P1-04 拍板）。
12. **设计文档回写清单（T10-5 交付）**：① §1.2/§6「不引入 fastapi/uvicorn（M4）」→ 解除；② §3 文件列表 host 包骨架 → 填充实际文件；③ §8 红线 8「唯一 asyncio.run 在 CLI 入口」→ 增补「serve 命令经 uvicorn.run 托管事件循环，CLI serve 命令内不再显式 asyncio.run」；④ §8 红线 1 增补「host 线上整形层」说明；⑤ §9.1 Q7 行回写落点（wire 整形 + 契约文档位置）；⑥ 依赖方向图 `cli → host → core` 修订。
13. **文档锚点**：新模块文档头标注「本模块的 X 指的是…不是…」（memory：持久化记忆条目不是会话消息；skills：SKILL.md 提示词包不是 MCP 工具；runs：任务时间线不是 tasks 表计划节点；wire：TS 线上事件不是 core 内部事件）。三处有意偏离显式标注：runs 的 tool ok 判定（本版 tool 落库为 Observation 文本 → 恒 true）、记忆 DTO 维度缺省（importance/confidence 固定值）、pause 为 abort+标记（非引擎暂停点）。

## B4. 任务依赖图

```mermaid
graph TD
    T101[T10-1 host 基础设施+静态+SSE+serve+spike] --> T104[T10-4 host 全量路由+SessionHub+wire 整形+DTO]
    T102[T10-2 core 记忆+Skills+4 工具+注入链] --> T104
    T103[T10-3 core 检索+store 扩展+replay] --> T104
    T104 --> T105[T10-5 集成验收：真实 dist 指纹 E2E+F20–F23 回归]
```
