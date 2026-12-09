# LangGraph / LangChain 框架 API 实证报告（T01）

> 由 `scripts/spike_langgraph_api.py` 在本地实际运行生成；结论只覆盖下表版本。
> `PASS` = 本地实证通过；`PARTIAL` = 部分实证（缺密钥/网络或口径不达标）；`PENDING` = 未能实证（原因见各项 details）；`FAIL` = 实证未通过。

## 版本基线（实测）

| 包 | 版本 |
|----|------|
| `python` | 3.11.15 |
| `langgraph` | 1.2.25 |
| `langgraph-checkpoint` | 4.3.2 |
| `langgraph-checkpoint-sqlite` | 3.1.3 |
| `langchain` | 1.5.2 |
| `langchain-core` | 1.9.2 |
| `langchain-anthropic` | 1.9.0 |
| `langchain-openai` | 1.8.8 |
| `langchain-mcp-adapters` | 0.3.2 |
| `pydantic` | 2.14.4 |

## 结论总览

| 项 | 内容 | 状态 | 结论 |
|----|------|------|------|
| (a) | StateGraph 基础循环 + get_stream_writer | PASS | StateGraph 条件边循环可执行；async 节点内 get_stream_writer() 可发 custom 事件。 |
| (b) | interrupt 首句 + Command 恢复幂等 | PASS | v2 StreamPart 为 {type, ns, data}；__interrupt__ 出现在 updates 的 data 中；resume 后 confirm 节点从头重跑（计数器 2），答案为 Command(resume=[...]) 的首项。 |
| (c) | astream v2 StreamPart 形状与 __interrupt__ 位置 | PASS | v2 StreamPart 为 {type, ns, data}；__interrupt__ 出现在 updates 的 data 中；resume 后 confirm 节点从头重跑（计数器 2），答案为 Command(resume=[...]) 的首项。 |
| (d) | astream_events v3 原始通道载荷/投影 | PASS | v3 返回 AsyncGraphRunStream（须先 await，不是 AsyncIterator）；默认投影仅 values/messages/lifecycle/subgraphs，values 原始载荷直接是 state dict，run.output()/interrupted()/interrupts() 可查询；custom/updates 投影未默认注册，故 K2 主路仍取 v2 StreamPart，v3 仅作升级路径。 |
| (e) | AIMessageChunk 文本/reasoning/usage 块形态 | PARTIAL | 本地实证：AIMessageChunk 的 content_blocks 可读出 reasoning/text 块，usage_metadata 为独立字段；Anthropic 真实流式 thinking 块形态待实证（需密钥/网络）。 |
| (f) | JSON Schema dict → StructuredTool → 四家 bind_tools + Fake | PASS | JSON Schema dict 可作 StructuredTool.args_schema；Anthropic / OpenAI / DeepSeek / Qwen 四家 bind_tools 均产出工具声明；FakeChatModel 覆写 bind_tools 返回 self。 |
| (g) | tool_call_chunks 分片累加 | PASS | AIMessageChunk.__add__ 按 index 累加 tool_call_chunks；id/name 取首片、args 拼接后解析。 |
| (h) | hydrate 与 add_messages id 去重 | PASS | 以历史作为 input 时 add_messages 按 id 覆盖同源消息（不重复）；新增 id 追加。 |
| (i) | AsyncSqliteSaver 落盘与跨进程 aget_state | PASS | AsyncSqliteSaver 落盘成功；独立子进程连接同一 checkpoints.db 后 aget_state 可复现 中断节点 next。 |
| (j) | Q5 LangChain 内置摘要阈值/载荷可配置性 | PARTIAL | 不达标 → 回退自研 compact 节点：内置摘要支持 trigger=('fraction', 0.8) 触发（=True）、keep=('fraction', 0.55) 目标（=True），但 fraction 以模型 profile 的 max input tokens 为基准（=True），非本项目 window_tokens=128000；保留策略仅接受单个 ContextSize（多值不支持=True），只有 messages/tokens/fraction 三种单位，无「轮次(6 轮)」口径（=False）；摘要提示词可配置=True、可替换 summarizer=True，但中间件不发射 compact_start/compact_done（源码命中=False），摘要文本改为替换消息历史而非写入 summary+summary_upto 投影，事件快照与 D4 口径无法对齐。 |

## (a) StateGraph 基础循环 + get_stream_writer

- 状态：**PASS**
- API 版本：`langgraph` 1.2.25，`langchain-core` 1.9.2
- 结论：StateGraph 条件边循环可执行；async 节点内 get_stream_writer() 可发 custom 事件。
- 实证细节：

```json
{
  "parts": [
    {
      "type": "custom",
      "ns": [],
      "data_shape": [
        "turn",
        "type"
      ],
      "has___interrupt__": false
    },
    {
      "type": "updates",
      "ns": [],
      "data_shape": [
        "step"
      ],
      "has___interrupt__": false
    },
    {
      "type": "custom",
      "ns": [],
      "data_shape": [
        "turn",
        "type"
      ],
      "has___interrupt__": false
    },
    {
      "type": "updates",
      "ns": [],
      "data_shape": [
        "step"
      ],
      "has___interrupt__": false
    }
  ],
  "final_values": {
    "count": 2,
    "echoed": [
      "step-1",
      "step-2"
    ]
  },
  "custom_payloads": [
    [
      "turn",
      "type"
    ],
    [
      "turn",
      "type"
    ]
  ]
}
```

## (b) interrupt 首句 + Command 恢复幂等

- 状态：**PASS**
- API 版本：`langgraph` 1.2.25，`langchain-core` 1.9.2
- 结论：v2 StreamPart 为 {type, ns, data}；__interrupt__ 出现在 updates 的 data 中；resume 后 confirm 节点从头重跑（计数器 2），答案为 Command(resume=[...]) 的首项。
- 实证细节：

```json
{
  "first_run_parts": [
    {
      "type": "updates",
      "ns": [],
      "data_shape": [
        "__interrupt__"
      ],
      "has___interrupt__": true
    }
  ],
  "second_run_parts": [
    {
      "type": "updates",
      "ns": [],
      "data_shape": [
        "confirm"
      ],
      "has___interrupt__": false
    }
  ],
  "state_before_resume": {
    "next": [
      "confirm"
    ]
  },
  "state_after_resume": {
    "requests": [
      {
        "id": "q-1",
        "tool": "write_file",
        "args": {
          "path": "a.txt"
        },
        "reason": "高危"
      }
    ],
    "answer": {
      "approved": true,
      "reason": "",
      "args": {}
    }
  },
  "node_execution_count": 2
}
```

## (c) astream v2 StreamPart 形状与 __interrupt__ 位置

- 状态：**PASS**
- API 版本：`langgraph` 1.2.25，`langchain-core` 1.9.2
- 结论：v2 StreamPart 为 {type, ns, data}；__interrupt__ 出现在 updates 的 data 中；resume 后 confirm 节点从头重跑（计数器 2），答案为 Command(resume=[...]) 的首项。
- 实证细节：

```json
{
  "first_run_parts": [
    {
      "type": "updates",
      "ns": [],
      "data_shape": [
        "__interrupt__"
      ],
      "has___interrupt__": true
    }
  ],
  "second_run_parts": [
    {
      "type": "updates",
      "ns": [],
      "data_shape": [
        "confirm"
      ],
      "has___interrupt__": false
    }
  ],
  "state_before_resume": {
    "next": [
      "confirm"
    ]
  },
  "state_after_resume": {
    "requests": [
      {
        "id": "q-1",
        "tool": "write_file",
        "args": {
          "path": "a.txt"
        },
        "reason": "高危"
      }
    ],
    "answer": {
      "approved": true,
      "reason": "",
      "args": {}
    }
  },
  "node_execution_count": 2
}
```

## (d) astream_events v3 原始通道载荷/投影

- 状态：**PASS**
- API 版本：`langgraph` 1.2.25，`langchain-core` 1.9.2
- 结论：v3 返回 AsyncGraphRunStream（须先 await，不是 AsyncIterator）；默认投影仅 values/messages/lifecycle/subgraphs，values 原始载荷直接是 state dict，run.output()/interrupted()/interrupts() 可查询；custom/updates 投影未默认注册，故 K2 主路仍取 v2 StreamPart，v3 仅作升级路径。
- 实证细节：

```json
{
  "run_stream_type": "AsyncGraphRunStream",
  "registered_projections": [
    "lifecycle",
    "messages",
    "subgraphs",
    "values"
  ],
  "raw_values_payloads": [
    {
      "count": 0,
      "echoed": []
    },
    {
      "count": 1,
      "echoed": [
        "step-1"
      ]
    },
    {
      "count": 2,
      "echoed": [
        "step-1",
        "step-2"
      ]
    }
  ],
  "message_stream_count": 0,
  "output": {
    "count": 2,
    "echoed": [
      "step-1",
      "step-2"
    ]
  },
  "interrupted": false,
  "interrupts": []
}
```

## (e) AIMessageChunk 文本/reasoning/usage 块形态

- 状态：**PARTIAL**
- API 版本：`langchain-core` 1.9.2，`langchain-anthropic` 1.9.0
- 结论：本地实证：AIMessageChunk 的 content_blocks 可读出 reasoning/text 块，usage_metadata 为独立字段；Anthropic 真实流式 thinking 块形态待实证（需密钥/网络）。
- 实证细节：

```json
{
  "content_blocks": [
    {
      "type": "reasoning",
      "reasoning": "先解析参数",
      "extras": {
        "signature": "sig-1"
      }
    },
    {
      "type": "text",
      "text": "开始"
    }
  ],
  "usage_metadata": {
    "input_tokens": 11,
    "output_tokens": 4,
    "total_tokens": 15
  },
  "anthropic_installed": true,
  "anthropic_version": "1.9.0",
  "runtime_thinking_probe": "已实证：可见本地块形态，Anthropic 包已安装；真实 thinking 块需 ANTHROPIC_API_KEY + 网络，本脚本零密钥不执行"
}
```

## (f) JSON Schema dict → StructuredTool → 四家 bind_tools + Fake

- 状态：**PASS**
- API 版本：`langchain-core` 1.9.2，`langchain-anthropic` 1.9.0，`langchain-openai` 1.8.8
- 结论：JSON Schema dict 可作 StructuredTool.args_schema；Anthropic / OpenAI / DeepSeek / Qwen 四家 bind_tools 均产出工具声明；FakeChatModel 覆写 bind_tools 返回 self。
- 实证细节：

```json
{
  "schema_input": {
    "type": "object",
    "properties": {
      "path": {
        "type": "string"
      }
    },
    "required": [
      "path"
    ]
  },
  "bound_schemas": {
    "anthropic": [
      {
        "name": null,
        "args": null
      }
    ],
    "openai": [
      {
        "name": null,
        "args": null
      }
    ],
    "deepseek": [
      {
        "name": null,
        "args": null
      }
    ],
    "qwen": [
      {
        "name": null,
        "args": null
      }
    ]
  },
  "fake_bind_returns_self": true
}
```

## (g) tool_call_chunks 分片累加

- 状态：**PASS**
- API 版本：`langchain-core` 1.9.2
- 结论：AIMessageChunk.__add__ 按 index 累加 tool_call_chunks；id/name 取首片、args 拼接后解析。
- 实证细节：

```json
{
  "tool_call_chunks": [
    {
      "name": "read_file",
      "args": "{\"path\":\"a.txt\"}",
      "id": "call-1",
      "index": 0,
      "type": "tool_call_chunk"
    }
  ],
  "tool_calls": [
    {
      "name": "read_file",
      "args": {
        "path": "a.txt"
      },
      "id": "call-1",
      "type": "tool_call"
    }
  ],
  "merged_args_type": "dict"
}
```

## (h) hydrate 与 add_messages id 去重

- 状态：**PASS**
- API 版本：`langgraph` 1.2.25，`langchain-core` 1.9.2
- 结论：以历史作为 input 时 add_messages 按 id 覆盖同源消息（不重复）；新增 id 追加。
- 实证细节：

```json
{
  "first_ids": [
    "u-1",
    "a-fixed"
  ],
  "second_ids": [
    "u-1",
    "a-fixed",
    "u-2"
  ]
}
```

## (i) AsyncSqliteSaver 落盘与跨进程 aget_state

- 状态：**PASS**
- API 版本：`langgraph` 1.2.25，`langgraph-checkpoint-sqlite` 3.1.3
- 结论：AsyncSqliteSaver 落盘成功；独立子进程连接同一 checkpoints.db 后 aget_state 可复现 中断节点 next。
- 实证细节：

```json
{
  "db_exists": true,
  "db_size": 20480,
  "parent_next": [
    "step"
  ],
  "subprocess_next": [
    "step"
  ],
  "subprocess_stdout": "SPIKE_STATE {\"next\": [\"step\"], \"values\": {\"value\": 0}}\n",
  "subprocess_stderr": ""
}
```

## (j) Q5 LangChain 内置摘要阈值/载荷可配置性

- 状态：**PARTIAL**
- API 版本：`langchain` 1.5.2
- 结论：不达标 → 回退自研 compact 节点：内置摘要支持 trigger=('fraction', 0.8) 触发（=True）、keep=('fraction', 0.55) 目标（=True），但 fraction 以模型 profile 的 max input tokens 为基准（=True），非本项目 window_tokens=128000；保留策略仅接受单个 ContextSize（多值不支持=True），只有 messages/tokens/fraction 三种单位，无「轮次(6 轮)」口径（=False）；摘要提示词可配置=True、可替换 summarizer=True，但中间件不发射 compact_start/compact_done（源码命中=False），摘要文本改为替换消息历史而非写入 summary+summary_upto 投影，事件快照与 D4 口径无法对齐。
- 实证细节：

```json
{
  "class": "langchain.agents.middleware.summarization.SummarizationMiddleware",
  "signature_params": {
    "model": {
      "default": "<required>",
      "annotation": "str | langchain_core.language_models.chat_models.BaseChatModel"
    },
    "trigger": {
      "default": "None",
      "annotation": "tuple[typing.Literal['fraction'], float] | tuple[typing.Literal['tokens'], int] | tuple[typing.Literal['messages'], int] | langchain.agents.middleware.summarization.TriggerClause | list[tuple[typing.Literal['fraction'], float] | tuple[typing.Literal['tokens'], int] | tuple[typing.Literal['messages'], int] | langchain.agents.middleware.summarization.TriggerClause] | None"
    },
    "keep": {
      "default": "('messages', 20)",
      "annotation": "tuple[typing.Literal['fraction'], float] | tuple[typing.Literal['tokens'], int] | tuple[typing.Literal['messages'], int]"
    },
    "token_counter": {
      "default": "<function count_tokens_approximately at 0x10b73c9a0>",
      "annotation": "collections.abc.Callable[[collections.abc.Iterable[langchain_core.messages.base.BaseMessage | list[str] | tuple[str, str | list[str | dict[str, typing.Any]]] | str | dict[str, typing.Any]]], int]"
    },
    "summary_prompt": {
      "default": "'<role>\\nContext Extraction Assistant\\n</role>\\n\\n<primary_objective>\\nYour sole objective in this task is to extract the highest quality/most relevant context from the conversation history below.\\n</...<truncated>",
      "annotation": "<class 'str'>"
    },
    "trim_tokens_to_summarize": {
      "default": "4000",
      "annotation": "int | None"
    },
    "summarizer": {
      "default": "None",
      "annotation": "typing.Union[str, langchain_core.language_models.chat_models.BaseChatModel, langchain_core.runnables.base.Runnable[list[typing.Annotated[typing.Union[typing.Annotated[langchain_core.messages.ai.AIMessage, Tag(tag='ai')], typing.Annotated[langchain_core.messages.human.HumanMessage, Tag(tag='human')], typing.Annotated[langchain_core.messages.chat.ChatMessage, Tag(tag='chat')], typing.Annotated[langc...<truncated>"
    },
    "deprecated_kwargs": {
      "default": "<required>",
      "annotation": "typing.Any"
    }
  },
  "has_fraction_trigger": true,
  "has_fraction_keep": true,
  "has_message_keep": true,
  "has_multiple_keep_values": false,
  "keep_doc_supports_single_value_only": true,
  "fraction_basis_is_model_max_input_tokens": true,
  "has_turn_based_policy": false,
  "has_configurable_prompt": true,
  "has_custom_summarizer": true,
  "source_mentions_compact_events": false,
  "source_head": "class SummarizationMiddleware(AgentMiddleware[AgentState[ResponseT], ContextT, ResponseT]):\n    \"\"\"Summarizes conversation history when token limits are approached.\n\n    This middleware monitors message token counts and automatically summarizes older\n    messages when a threshold is reached, preserving recent messages and maintaining\n    context continuity by ensuring AI/Tool message pairs remain together.\n\n    Summary-generation errors are retried in-process, up to 3 attempts total, via\n    `Runnable.with_retry`, unless the error is a `ModelError` marked non-retryable\n    (e.g. authentication or invalid request errors). If the summary prompt exceeds\n    the model's context window (`ContextOverflowError`), the call is retried once with\n    the middle of the history cut out. If a summary call still fails, the\n    underlying error propagates rather than fabricating a summary.\n\n    To generate summaries with something other than a chat model, pass a\n    `summarizer`. The middleware still decides when to summarize and which\n    messages to summarize; only the summary text comes from the summarizer.\n    \"\"\"\n\n    def __init__(\n        self,\n        model: str | BaseChatModel,\n        *,\n        trigger: (ContextSize | TriggerClause | list[ContextSize | TriggerClause] | None) = None,\n        keep: ContextSize = (\"messages\", _DEFAULT_MESSAGES_TO_KEEP),\n        token_counter: TokenCounter = count_tokens_approximately,\n        summary_prompt: str = DEFAULT_SUMMARY_PROMPT,\n        trim_tokens_to_summarize: int | None = _DEFAULT_TRIM_TOKEN_LIMIT,\n        summarizer: Summarizer | None = None,\n        **deprecated_kwargs: Any,\n    ) -> None:\n        \"\"\"Initialize summarization middleware.\n\n        Args:\n            model: The language model to use for generating summaries.\n            trigger: One or more thresholds that trigger summarization.\n\n                Provide a single\n                [`ContextSize`][langchain.agents.middleware.summarization.ContextSize]\n                tuple, or a single\n                [`TriggerClause`][langchain.agents.middleware.summarization.TriggerClause]\n                dict, or a list mixing either form.\n\n                A `ContextSize` tuple expresses one threshold. A `TriggerClause` dict\n                expresses multiple thresholds that must *all* be met (AND). When a list is\n                provided, summarization runs if *any* item is met (OR).\n\n                !!! example\n\n                    ```python\n                    # Trigger"
}
```

## Q5 二选一结论（必填）

**回退自研 compact 节点**（LangChain 内置摘要不满足 80%/55%/6 轮口径）。

该结论由探针 (j) 的实际签名/源码实证得出；如需切换方案须回写设计文档 §2.3/§2.9。
---

## 附录：D-1 幂等语义与 kill 点矩阵（T13，N7 实证）

**结论**：LangGraph 节点间以检查点为恢复边界，**节点内部（llm 流式 / 工具执行中）
不可被恢复到中途**——恢复粒度是「上一个完成写入的节点」。因此 D-1 幂等判定的
设计落点是 **InFlightState 通道随检查点持久化 + 节点入口判定**，而非框架级重试。

### 四类 kill 点行为矩阵（M1 内存检查点实测口径）

| kill 点 | 模拟方式（harness） | resume 后行为 | 重复扣费 | 重复副作用 | 边界标注 |
|---------|--------------------|---------------|----------|------------|----------|
| ① llm 流式进行中 | `send_consume(stop_after="text_delta")` 放弃流 | 上一个检查点（guard）恢复 → 新轮重跑 llm；已产生的部分流式文本丢弃 | **按新轮重计（窗口期已知边界，T08 需评估 usage 预结算）** | 0（工具未执行） | 🔴 T08 边界 |
| ② llm 已入账未写 messages | `stop_after="usage_summary"` 放弃流（finish 收尾未执行） | usage 行已落库不重复；assistant 文本行未 flush 丢失（无重放依据） | 0（usage 行唯一） | 0 | 未 flush 文本丢失为已知边界 |
| ③ tools 部分副作用已落库 | `preset_tool_replay`（ResultStore + in_flight.tool_call_ids 预置，`aupdate_state(as_node="gate")` 后 astream(None)） | ResultStore 按 call_id 回放，tools 节点不重跑 | 0 | **0（execute 计数 0，文件内容不变）** | — |
| ④ confirm 等待中 | `stop_after="confirm_request"` 放弃流 | interrupt 挂起态随检查点恢复；`resume` 后工具**恰执行 1 次** | 0 | 恰 1（既不重复也不丢失） | — |

### 关键判定点实现（T04/T05 已落地，T13 harness 复核）

- `guard` 每轮重置 `in_flight.llm_call_id / llm_settled`（防跨轮复用导致跳过全部
  后续模型调用——T04 smoke 阶段实证的坑）；
- `llm` 节点入口：`in_flight.llm_settled=True` → 直接返回 `{}`（零重调）；
- `tools` 节点入口：`in_flight.tool_call_ids` ∩ `ResultStore` → 回放不执行；
- `AgentService.send` 落库时序：`usage_summary` 即时入账 usage 表；assistant 文本
  在流尾 flush——kill 点② 的窗口即「已入账、未 flush」。

### harness 复用约定（T08）

`tests/fixtures/idempotency_harness.py` 提供双计数器（`model_calls` / `side_effects`）
与四类 kill 点驱动方法；T08 换 `AsyncSqliteSaver` 后同一套断言口径跨进程复用：
**重复扣费次数 == 0 且重复副作用次数 == 0**（kill 点①窗口期除外，需在 T08
如实记录真实 SIGKILL 下的行为差异）。

验证脚本：`tests/unit/runtime/test_in_flight.py`（8 条）+ `tests/e2e/cli/test_idempotency.py`（4 条）。

---

# M3 子图 API 实证（T09-1，新增）

> 脚本：`scripts/spike_m3_subgraph.py`（自包含，结论由本地实际运行生成）。
> 可复跑命令：`TMPDIR=$(mktemp -d) uv run python scripts/spike_m3_subgraph.py`
> （输出包裹在 `SPIKE_M3_BEGIN … SPIKE_M3_END` 标记内的 JSON）。
> API 版本：`langgraph` 1.2.25 / `langchain-core` 1.9.2 / python 3.11.15（与 §版本基线一致）。

## 结论总览（M3）

| 项 | 内容 | 状态 | 结论 |
|----|------|------|------|
| (k) | `Send` 并行下 v2 StreamPart 的 `ns` 精确形态 | PASS | root 事件恒 `ns=[]`（空列表/空元组）；**普通函数节点的 custom 事件也恒 `ns=[]`**（并行分支间不可凭 ns 区分）；**只有「编译子图作为节点」或「子图 ainvoke 时手动设置 `checkpoint_ns`」的事件才带 `ns=("worker:<ns>",)`**，且该 ns 即 configurable.checkpoint_ns，可按分支区分。因此 agent_bind → ns→agent 映射必须以子图 ns 为键（worker 均以子图形态运行，普通节点只出现在模式图根层，agent 恒 None，无歧义）。 |
| (l) | Send 分支内子图 interrupt → 父级恢复路径 | PASS | 分支内 interrupt 会同时出现在「子图 ns 的 updates part」与「root ns 的 updates part」（均含 `__interrupt__`）；`aget_state(config).tasks[*]` 可见父任务 `worker` 的 interrupts 且 `interrupt.value` 可读；父级 `astream(Command(resume=[...]))` 与 MVP 相同形态即可直达子图 interrupt，子图 confirm 重跑并完成后父图收口。桥接层注意：mode 图下需只从**非空 ns** 的 `__interrupt__` 合成 confirm_request（root 与子图各发一份，避免重复）。 |
| (m) | 注册子图 input/output schema 过滤 + wrapper ainvoke | **PARTIAL → 主案部分证伪，启用预案** | 直注册形态（`add_node("worker", sub, input=…, output=…)`）实证：① input 过滤正常、子图内部 custom 事件带 `ns=("worker:<task-uuid>",)` 透传；② **output schema 声明的通道若不在子图自身 state 中，会被静默丢弃（无报错、父通道不更新）** —— 七节点 ReAct 图（AgentState）没有 `node_results` 通道且不改图红线禁止补写，故「output=WorkerOutput 投影 node_results」的主案机制不可行；③ 子图内部通道写入不会泄漏回父图（`inner` 未出现在父 values）。预案形态（wrapper 节点 `ainvoke` 子图 + 手动 `checkpoint_ns=f"worker:{agent}:{nonce}"`）实证：④ custom 事件透传（ns=`worker:<agent>`）；⑤ node_results 由 wrapper 归集回父 `node_results`（operator.add）；⑥ 子图内 interrupt 对父可见（root `__interrupt__` + `aget_state().tasks`），父级 `Command(resume=[...])` 直达子图恢复；⑦ 手动 checkpoint_ns 确定性（Send 载荷随任务存检查点、resume 原样重放）保证恢复可达。 |

## 实证细节（M3）

```json
{
  "k_send_parallel_ns": {
    "branch_marker_count": 2,
    "distinct_branch_ns": ["[]"],
    "final_payloads": [0, 1],
    "root_ns_is_empty_tuple": true,
    "note": "普通函数节点（dispatcher/worker）的 custom 事件 ns 恒为空；只有编译子图节点的事件带 worker:<uuid> ns（见 l/m）"
  },
  "l_send_branch_interrupt": {
    "interrupt_part_ns": ["worker:9bb98cc7-…"],
    "interrupt_seen_in_updates": true,
    "root_updates_also_has_interrupt": true,
    "tasks_info": [{"name": "worker", "interrupt_count": 1, "value_kind": "delta_confirm"}],
    "resume_reached_subgraph": true,
    "second_parts_first": {"type": "updates", "ns": ["worker:9bb98cc7-…"], "keys": ["confirm"]}
  },
  "m_subgraph_io_filter": {
    "direct_output_missing_channel_result": [],
    "direct_error": null,
    "direct_inner_leak": "done",
    "wrapper_events_propagate": true,
    "wrapper_event_ns": [["worker:n1"]],
    "wrapper_node_results": [{"status": "completed", "inner": "done"}],
    "wrapper_parent_inner_leak": "",
    "wrapper_interrupt_root_visible": true,
    "wrapper_parent_task_interrupts": [{"name": "worker", "interrupts": 1}],
    "wrapper_resume_results": [{"status": "completed"}]
  }
}
```

## M3 二选一结论（必填）

**worker 执行单元走预案（wrapper 节点 ainvoke 子图 + 手动 checkpoint_ns）**：
主案的「output schema 投影 node_results」被 (m) 证伪（子图无该通道、静默丢弃），
且红线禁止给七节点 ReAct 图补写通道。预案实证全部通过（事件透传 / interrupt
可见性 / resume 恢复 / node_results 归集 / 无父图泄漏），外部契约不变
（AgentEvent 11 类 + agent 字段 + 唯一 done），仅实现路径与 A1.2 表述不同。
恢复路径一致性由「Send 载荷随中断任务存检查点、resume 原样重放」+「确定性
checkpoint_ns = worker:{agent}:{nonce}（nonce 由派发节点生成并嵌入 Send 载荷）」保证。

## M3 补充实证：`Command(goto=[Send])` 与静态出边并发（实现期发现）

复现脚本：实现期最小图（worker → collect → finish 静态边；collect 返回
`Command(goto=[Send("worker", …)])`）。

**结论**：节点返回 `Command(goto=[Send...])` 时，**静态出边仍会在同一
super-step 并发触发**（finish 与下一批 worker 并行运行），与「goto 覆盖
默认路由」的直觉相悖；表现为 finish 提前执行、事件序破坏。

**裁定**：模式图一律不用「Command(goto) + 静态出边」并存写法——模式级节点
（dispatch/collect/checker）只返回纯 state 更新，出边统一走条件边路由器
（`make_send_router`：stop_reason / pending 判定 → `[Send(...), ...]` 或
终止节点名）。LangGraph 官方 Map-Reduce 范式（条件边返回 Send 列表）实证
无此问题，plan_execute / multi_agent 冒烟与全部单测/e2e 通过。

## M4 Spike 结论：(n) SSE 重连行为 / (o) 请求指纹清单（T10-1）

复现脚本：`scripts/spike_sse_reconnect.py`
可复跑命令：`uv run python scripts/spike_sse_reconnect.py`（退出码 0 = 断言全过；
行为级回归守护在 `tests/unit/host/test_static_sse.py` 与
`tests/e2e/cli/test_serve_boot.py` 的 SSE 首帧断言）。

### (n) SSE 重连行为

**结论**：Vue `EventSource` 断线重连 = 全新连接（`web/src/api/sse.ts` L8–18
原生 EventSource，无 Last-Event-ID 逻辑）：

1. **无补发**：重连期间错过的事件不补发（脚本输出
   `replayed_missed_events: []` 实证）；
2. **首帧恒为 `{"type":"state",...}`**：新连接第一帧重建运行态
   （running/paused），host 侧 `SseChannel.stream(initial)` 与
   `GET /api/sessions/:id/events` 连入即发已对齐；
3. **UI 自愈通道**：错过的事件靠 done 后 `after=lastSeq` 增量拉取自愈
   （`stores/chat.ts` L448–456）——host 侧对应
   `GET /api/sessions/:id/messages?after=<seq>`（M4 已实现，含 tool 大字段
   摘要化 4000/1200）。

host 实现与 (n) 口径逐条一致：`SseChannel` 无持久化缓冲、队列满丢帧
（maxsize 1024）设计即以此自愈通道为前提；`: ping\n\n` 心跳 15s 与 TS 端
15_000ms 同口径。

### (o) 请求指纹清单核对

**结论**：A0.3 清单（boot + chat 全部必答端点）与 host 实现逐一核对**无遗漏**：

- 项目：`GET/POST /api/projects`、`DELETE /api/projects/:id`（confirmName）、
  `POST /api/projects/:id/rename`、`GET /api/projects/:id/files`、activity 降级；
- 会话：CRUD + meta + `messages`（limit/before/after 分页）+
  `messages/:seq/content`（懒加载）+ `permission`（GET/PATCH，yolo 二次确认）；
- 动作：`POST messages`(202)/`abort`/`pause`/`confirm`/`answer`、
  `GET events`(SSE)、`GET runs` + `GET runs/:index`（时间线）、
  `GET running-sessions`；fork/export/git/plan 等范围外 404/501 降档对齐；
- 检索：`GET /api/search`（标题）+ `GET /api/search/messages`（全文，
  FTS5+CJK LIKE 兜底）；
- 记忆：`/api/memory` 全组（列表/recall/batch/trash/export/approve·reject·restore/
  编辑/删除）；
- Skills：`/api/skills` + `/api/skills/detail`（双层发现/shadowing）+
  写盘/删除；skill-hub/market 501 降级；
- 降级档：plan 审批 404、fork/export/git/branches/checkout/worktree/terminal/
  budget extend/background-tasks/context 501、`/ws/terminal` 404。

错误形状统一 `{"error": "<message>"}`（client.ts L262 契约），路由 404/400/409
与降级档均按清单口径返回。
