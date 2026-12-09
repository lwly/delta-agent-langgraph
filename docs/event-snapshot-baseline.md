# Q3 事件快照基线（T14）

> 本文的「快照」指 `AgentEvent.model_dump(by_alias=True)` 的**契约载荷**
> （字段名、camelCase 别名、默认值、11 类 type 字面量、事件序列），不是 UI 截图。
> 基线只覆盖 M1–M2 的 11 类事件；新增事件须先回写设计 §2.6 并重审基线。

## 1. 锁定版本

| 项 | 值 |
|----|----|
| 旧版仓库 | `~/work/project/delta-agent-python` |
| 基线 commit | `ad396e47a666ccdfb312771762282549a0eedda5`（`git rev-parse HEAD` 实测） |
| 快照格式 | `lg-event-snapshot-v1`（schema：`tests/fixtures/snapshots/schema.json`） |
| Golden | `tests/fixtures/snapshots/golden.json`（`sort_keys=True` 稳定字段排序） |

导出时使用旧项目自身 `.venv`，避免把旧版依赖装进本仓库。旧仓库工作树可能有其他任务的未提交改动；基线所依赖的
`packages/shared/src/delta_agent_shared/events.py` 与 `packages/core/src/delta_agent_core/engine/react.py`
相对 HEAD 均无 diff（已用 `git diff --exit-code` 校验）。若 commit 变化，`--export` 会拒绝覆盖基线，
必须重新评审 PINNED_COMMIT。

## 2. 重新导出与比对

```bash
cd ~/work/project/delta-agent-langgraph
uv run python scripts/compare_event_snapshots.py --export            # 从旧版重导出 golden
uv run python scripts/compare_event_snapshots.py --compare --self    # 旧版自身输出自举验证
uv run python scripts/compare_event_snapshots.py --compare           # 校验新版 AgentEvent 11 类签名
uv run python scripts/compare_event_snapshots.py --compare --input candidate.json
```

比对逻辑（`scripts/compare_event_snapshots.py::compare_snapshots`）：

1. 先比对 11 类 type 字面量集合，候选**多出任何 type 即失败**；再逐字段比对 alias / required / default / 归一化注解。
2. 逐场景比对 `scenes.scripted` / `scenes.error` / `scenes.burn` / `confirm_flow`：
   先比长度，再按 index 比 `type`，最后比契约字段（按 alias 排序、只取契约字段，忽略非契约字段）。
3. 首个差异输出 `path[index] (type).字段: expected=… actual=…`，退出码 1。

## 3. Golden 内容

### 3.1 字段签名（12 字段 / 11 类事件）

`AgentEvent` 字段（字段名 → 别名 / 必填 / 默认值）：
`type→type` 必填；`turn→turn` None；`text→text` None；`call→call` None；`result→result` None；
`ms→ms` None；`request→request` None；`used_pct→usedPct` None；`before_tokens→beforeTokens` None；
`after_tokens→afterTokens` None；`usage→usage` None；`error→error` None。

11 类 type（逐字）：`text_delta`、`thinking_delta`、`tool_call_start`、`tool_result`、
`confirm_request`、`budget_warning`、`compact_start`、`compact_done`、`usage_summary`、`error`、`done`。

### 3.2 事件序列

| 场景 | 事件序列 | 来源 |
|------|----------|------|
| `scripted` | `tool_call_start → tool_result → text_delta → usage_summary → done` | 旧版 `ReactEngine` 实际运行（mock 两轮：工具调用 + 文本终止） |
| `error` | `error → text_delta("上游调用失败，终止") → usage_summary → done` | 旧版 `ReactEngine` 实际运行（不可重试 fatal 错误） |
| `burn` | `tool_call_start → tool_result → budget_warning(usedPct≥1) → text_delta → usage_summary → done` | 旧版 `ReactEngine` 实际运行（token_budget=100，usage 100+20） |
| `confirm_flow` | `tool_call_start → confirm_request → tool_result → usage_summary → done` | **合成**：旧版 shared 的 `ConfirmRequest`/`ToolCall`/`ToolResult`/`UsageSummary` 模型 + 设计 §2.6 顺序契约；旧版引擎不直接发 `confirm_request`（由 CLI 权限层产生），故非运行时抓取 |

每个流以唯一 `done` 结尾；`text_delta` 的文本在 scripted/burn 为 `E2E_FAKE_DONE：任务已完成。`。

## 4. 已知边界

- 旧版 `types.py` 工作树在本次任务期间被并发加入 T10（P1）字段 `ToolResult.meta` / `SessionKind.router`；
  本基线只锁定 `AgentEvent` 及其载荷模型，不包含这两项 P1 字段。
- `confirm_flow` 为契约合成而非引擎运行时输出（见上表），用于守护 `confirm_request` 的载荷与顺序，不用于断言旧版 CLI 的确认交互细节。
- 本基线不覆盖提示词文本、CLI 渲染、会话库 schema；这些分别由 T04/T05/T14 之外的测试守护。
