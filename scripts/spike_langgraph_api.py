#!/usr/bin/env python3
"""T01 框架 API 实证脚本：(a)–(j) 十项 LangGraph/LangChain 可运行验证。

本模块的「实证」指的是对低阶 StateGraph / 流式 API / ChatModel API 的本地可运行验证，
不是产品 E2E 测试，也不是对厂商服务端行为的承诺。所有探针零网络零密钥：需要真实
API 密钥的项（如 Anthropic thinking 的真实流式块）如实标记「待实证」，不编造结果。

用法：::

    uv run python scripts/spike_langgraph_api.py --out docs/spike-langgraph-api.md

退出码默认恒为 0（诊断脚本）；加 ``--strict`` 时存在 PENDING/FAIL 项则返回 1。
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from importlib import import_module, metadata
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langgraph.graph.message import add_messages

ProbeFn = Callable[[], Awaitable[tuple[str, str, dict[str, Any]]]]


@dataclass
class Evidence:
    """单个探针的实证结论。"""

    key: str
    title: str
    status: str
    conclusion: str
    details: dict[str, Any] = field(default_factory=dict)


def _package_version(name: str) -> str:
    """返回已安装分发包版本，未安装时返回 not-installed。"""
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not-installed"


def _jsonable(value: Any) -> Any:
    """把不可 JSON 序列化的对象降级为 repr，便于报告落盘。"""
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return repr(value)


def _stream_part_summary(part: Any) -> dict[str, Any]:
    """v2 StreamPart 的形状摘要（不泄漏完整消息对象）。"""
    if not isinstance(part, dict) or "type" not in part:
        return {"raw_type": type(part).__name__}
    data = part.get("data")
    if isinstance(data, dict):
        data_shape: Any = sorted(str(key) for key in data)
        has_interrupt = "__interrupt__" in data
    elif isinstance(data, tuple):
        data_shape = [type(item).__name__ for item in data]
        has_interrupt = False
    else:
        data_shape = type(data).__name__
        has_interrupt = False
    return {
        "type": part.get("type"),
        "ns": part.get("ns"),
        "data_shape": data_shape,
        "has___interrupt__": has_interrupt,
    }


def _stream_event_summary(event: Any) -> dict[str, Any]:
    """v3 StreamEvent 的形状摘要。"""
    data = getattr(event, "data", None)
    return {
        "type": getattr(event, "type", None),
        "name": getattr(event, "name", None),
        "data_keys": (
            sorted(str(key) for key in data) if isinstance(data, dict) else type(data).__name__
        ),
        "has_messages_projection": hasattr(event, "messages"),
        "has_interrupts_projection": hasattr(event, "interrupts"),
        "has_interrupted_projection": hasattr(event, "interrupted"),
    }


async def _run_probe(key: str, title: str, probe: ProbeFn) -> Evidence:
    """执行探针，异常转为 PENDING 并保留原因（不编造结论）。"""
    try:
        status, conclusion, details = await probe()
        safe_details = {k: _jsonable(v) for k, v in details.items()}
        return Evidence(key, title, status, conclusion, safe_details)
    except Exception as exc:  # noqa: BLE001 - 诊断脚本需捕获全部框架异常
        return Evidence(
            key,
            title,
            "PENDING",
            f"待实证：{type(exc).__name__}: {exc}",
            {"exception": repr(exc)},
        )


# ── (a) StateGraph 基础循环 + get_stream_writer ────────────────────────────
class LoopState(TypedDict):
    """(a)/(d) 用的最小循环状态。"""

    count: int
    echoed: list[str]


def _build_loop_graph(checkpointer: Any = None) -> Any:
    """构造 count 0→1→2 的最小 StateGraph（含 custom 事件发射）。"""
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph

    async def step(state: LoopState) -> dict[str, Any]:
        count = state["count"] + 1
        try:
            from langgraph.config import get_stream_writer

            get_stream_writer()({"type": "turn", "turn": count})
        except Exception:  # noqa: BLE001 - writer 缺失不影响图循环实证
            pass
        return {"count": count, "echoed": [*state["echoed"], f"step-{count}"]}

    async def route(state: LoopState) -> str:
        return str(END) if state["count"] >= 2 else "step"

    builder = StateGraph(LoopState)
    builder.add_node("step", step)
    builder.add_edge(START, "step")
    builder.add_conditional_edges("step", route, {"step": "step", END: END})
    return builder.compile(checkpointer=checkpointer or InMemorySaver())


async def _probe_a() -> tuple[str, str, dict[str, Any]]:
    graph = _build_loop_graph()
    config = {"configurable": {"thread_id": "spike-a"}}
    parts: list[dict[str, Any]] = []
    async for part in graph.astream(
        {"count": 0, "echoed": []},
        config=config,
        stream_mode=["messages", "custom", "updates"],
        version="v2",
    ):
        parts.append(_stream_part_summary(part))
    snapshot = await graph.aget_state(config)
    custom_types = [p["data_shape"] for p in parts if p.get("type") == "custom"]
    passed = snapshot.values["count"] == 2 and snapshot.values["echoed"] == ["step-1", "step-2"]
    return (
        "PASS" if passed else "FAIL",
        "StateGraph 条件边循环可执行；async 节点内 get_stream_writer() 可发 custom 事件。"
        if passed
        else "循环结果不符合预期。",
        {"parts": parts, "final_values": dict(snapshot.values), "custom_payloads": custom_types},
    )


# ── (b)(c) interrupt 首句重跑 + v2 StreamPart / __interrupt__ ──────────────
class ConfirmState(TypedDict):
    """(b) 确认图状态。"""

    requests: list[dict[str, Any]]
    answer: dict[str, Any] | None


async def _probe_b_c() -> tuple[str, str, dict[str, Any]]:
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command, interrupt

    runs: list[int] = [0]

    async def confirm(state: ConfirmState) -> dict[str, Any]:
        runs[0] += 1
        # 首条语句：interrupt 之前零工作、零事件（R2 红线）。
        answers = interrupt({"kind": "delta_confirm", "requests": state["requests"]})
        return {"answer": answers[0]}

    builder = StateGraph(ConfirmState)
    builder.add_node("confirm", confirm)
    builder.add_edge(START, "confirm")
    builder.add_edge("confirm", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "spike-b"}}

    request = {"id": "q-1", "tool": "write_file", "args": {"path": "a.txt"}, "reason": "高危"}
    first_parts: list[dict[str, Any]] = []
    async for part in graph.astream(
        {"requests": [request], "answer": None},
        config=config,
        stream_mode=["messages", "custom", "updates"],
        version="v2",
    ):
        first_parts.append(_stream_part_summary(part))

    before = await graph.aget_state(config)
    second_parts: list[dict[str, Any]] = []
    async for part in graph.astream(
        Command(resume=[{"approved": True, "reason": "", "args": {}}]),
        config=config,
        stream_mode=["messages", "custom", "updates"],
        version="v2",
    ):
        second_parts.append(_stream_part_summary(part))
    after = await graph.aget_state(config)

    saw_interrupt = any(p.get("has___interrupt__") for p in first_parts)
    passed = (
        saw_interrupt
        and before.next == ("confirm",)
        and after.values["answer"]["approved"] is True
        and runs[0] == 2
    )
    return (
        "PASS" if passed else "FAIL",
        "v2 StreamPart 为 {type, ns, data}；__interrupt__ 出现在 updates 的 data 中；"
        "resume 后 confirm 节点从头重跑（计数器 2），答案为 Command(resume=[...]) 的首项。"
        if passed
        else "interrupt / resume 行为不符合预期。",
        {
            "first_run_parts": first_parts,
            "second_run_parts": second_parts,
            "state_before_resume": {"next": list(before.next)},
            "state_after_resume": dict(after.values),
            "node_execution_count": runs[0],
        },
    )


# ── (d) astream_events v3 投影 ─────────────────────────────────────────────
async def _probe_d() -> tuple[str, str, dict[str, Any]]:
    graph = _build_loop_graph()
    config = {"configurable": {"thread_id": "spike-d"}}
    # v3 的 astream_events 返回 awaitable 的 AsyncGraphRunStream，而非 AsyncIterator。
    run = await graph.astream_events(
        {"count": 0, "echoed": []}, config=config, version="v3"
    )
    projections = sorted(
        name
        for name in ("values", "messages", "custom", "updates", "lifecycle", "subgraphs")
        if hasattr(run, name)
    )
    raw_values: list[Any] = []
    message_streams = 0
    async with run:
        async for value in run.values:
            raw_values.append(_jsonable(value))
            if len(raw_values) >= 20:
                break
        async for _message in run.messages:
            message_streams += 1
    output = await run.output()
    interrupted = await run.interrupted()
    interrupts = await run.interrupts()
    passed = len(raw_values) >= 2 and output == {"count": 2, "echoed": ["step-1", "step-2"]}
    return (
        "PASS" if passed else "FAIL",
        "v3 返回 AsyncGraphRunStream（须先 await，不是 AsyncIterator）；默认投影仅 "
        "values/messages/lifecycle/subgraphs，values 原始载荷直接是 state dict，"
        "run.output()/interrupted()/interrupts() 可查询；custom/updates 投影未默认注册，"
        "故 K2 主路仍取 v2 StreamPart，v3 仅作升级路径。"
        if passed
        else "v3 投影行为不符合预期。",
        {
            "run_stream_type": type(run).__name__,
            "registered_projections": projections,
            "raw_values_payloads": raw_values,
            "message_stream_count": message_streams,
            "output": output,
            "interrupted": interrupted,
            "interrupts": interrupts,
        },
    )


# ── (e) AIMessageChunk 文本/reasoning/usage 形态 ───────────────────────────
async def _probe_e() -> tuple[str, str, dict[str, Any]]:
    from langchain_core.messages import AIMessageChunk

    chunk = AIMessageChunk(
        content=[
            {"type": "thinking", "thinking": "先解析参数", "signature": "sig-1"},
            {"type": "text", "text": "开始"},
        ],
        usage_metadata={"input_tokens": 11, "output_tokens": 4, "total_tokens": 15},
    )
    blocks = chunk.content_blocks
    anthropic_installed = True
    try:
        import_module("langchain_anthropic")
    except ImportError:
        anthropic_installed = False
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    runtime_status = (
        "已实证：可见本地块形态，Anthropic 包已安装"
        if anthropic_installed
        else "未实证：langchain-anthropic 未安装"
    )
    if not has_key:
        runtime_status += "；真实 thinking 块需 ANTHROPIC_API_KEY + 网络，本脚本零密钥不执行"
    return (
        "PARTIAL",
        "本地实证：AIMessageChunk 的 content_blocks 可读出 reasoning/text 块，"
        "usage_metadata 为独立字段；Anthropic 真实流式 thinking 块形态待实证（需密钥/网络）。",
        {
            "content_blocks": [_jsonable(b) for b in blocks],
            "usage_metadata": chunk.usage_metadata,
            "anthropic_installed": anthropic_installed,
            "anthropic_version": _package_version("langchain-anthropic"),
            "runtime_thinking_probe": runtime_status,
        },
    )


# ── (f) StructuredTool JSON Schema dict + 四家 bind_tools + FakeChatModel ──
async def _probe_f() -> tuple[str, str, dict[str, Any]]:
    from langchain_anthropic import ChatAnthropic
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.tools import StructuredTool
    from langchain_openai import ChatOpenAI

    def read_file(path: str) -> str:
        return path

    schema = {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
    }

    class _FakeChatModel(BaseChatModel):
        """spike 用最小 Fake：覆写 bind_tools，不发起真实调用。"""

        @property
        def _llm_type(self) -> str:
            return "spike-fake"

        def _generate(self, messages: Any, stop: Any = None, **kwargs: Any) -> Any:
            raise NotImplementedError("spike 不调用模型")

        async def _agenerate(self, messages: Any, stop: Any = None, **kwargs: Any) -> Any:
            raise NotImplementedError("spike 不调用模型")

        def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
            return self

    tool = StructuredTool.from_function(
        func=read_file,
        name="read_file",
        description="读取文件",
        args_schema=schema,  # type: ignore[arg-type]
    )
    fake = _FakeChatModel()
    bound_fake_is_self = fake.bind_tools([tool]) is fake

    models: dict[str, Any] = {
        "anthropic": ChatAnthropic(model="claude-sonnet-4-5", api_key="test-key", max_tokens=64),
        "openai": ChatOpenAI(model="gpt-4o-mini", api_key="test-key"),
        "deepseek": ChatOpenAI(
            model="deepseek-chat", api_key="test-key", base_url="https://api.deepseek.com/v1"
        ),
        "qwen": ChatOpenAI(
            model="qwen-plus",
            api_key="test-key",
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        ),
    }
    bound_schemas: dict[str, Any] = {}
    for name, model in models.items():
        bound = model.bind_tools([tool])
        bound_tools = getattr(bound, "kwargs", {}).get("tools", [])
        bound_schemas[name] = [
            {
                "name": getattr(item, "name", None),
                "args": getattr(item, "args", None),
            }
            for item in bound_tools
        ]

    passed = bound_fake_is_self and all(bound_schemas.values())
    return (
        "PASS" if passed else "FAIL",
        "JSON Schema dict 可作 StructuredTool.args_schema；Anthropic / OpenAI / DeepSeek / Qwen "
        "四家 bind_tools 均产出工具声明；FakeChatModel 覆写 bind_tools 返回 self。"
        if passed
        else "bind_tools 契约不符合预期。",
        {
            "schema_input": schema,
            "bound_schemas": bound_schemas,
            "fake_bind_returns_self": bound_fake_is_self,
        },
    )


# ── (g) tool_call_chunks 分片累加 ──────────────────────────────────────────
async def _probe_g() -> tuple[str, str, dict[str, Any]]:
    from langchain_core.messages import AIMessageChunk

    first = AIMessageChunk(
        content="",
        tool_call_chunks=[
            {"name": "read_file", "args": '{"pa', "id": "call-1", "index": 0},
        ],
    )
    second = AIMessageChunk(
        content="",
        tool_call_chunks=[{"args": 'th":"a.txt"}', "index": 0}],
    )
    merged = first + second
    tool_calls = merged.tool_call_chunks
    parsed = merged.tool_calls
    passed = len(parsed) == 1 and parsed[0]["name"] == "read_file" and parsed[0]["id"] == "call-1"
    return (
        "PASS" if passed else "FAIL",
        "AIMessageChunk.__add__ 按 index 累加 tool_call_chunks；id/name 取首片、args 拼接后解析。"
        if passed
        else "工具调用分片累加失败。",
        {
            "tool_call_chunks": tool_calls,
            "tool_calls": parsed,
            "merged_args_type": type(parsed[0]["args"]).__name__ if parsed else None,
        },
    )


# ── (h) hydrate + add_messages id 去重 ─────────────────────────────────────
async def _probe_h() -> tuple[str, str, dict[str, Any]]:
    from langchain_core.messages import AIMessage, HumanMessage
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph

    class ChatState(TypedDict):
        messages: Annotated[list[Any], add_messages]

    async def echo(state: ChatState) -> dict[str, Any]:
        return {"messages": [AIMessage(content="reply", id="a-fixed")]}

    builder = StateGraph(ChatState)
    builder.add_node("echo", echo)
    builder.add_edge(START, "echo")
    builder.add_edge("echo", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "spike-h"}}

    history = [HumanMessage(content="hi", id="u-1"), AIMessage(content="reply", id="a-fixed")]
    first = await graph.ainvoke({"messages": history}, config=config)
    second = await graph.ainvoke(
        {"messages": [*history, HumanMessage(content="again", id="u-2")]}, config=config
    )
    first_ids = [m.id for m in first["messages"]]
    second_ids = [m.id for m in second["messages"]]
    passed = len(first_ids) == 2 and second_ids == ["u-1", "a-fixed", "u-2"]
    return (
        "PASS" if passed else "FAIL",
        "以历史作为 input 时 add_messages 按 id 覆盖同源消息（不重复）；新增 id 追加。"
        if passed
        else "id 去重行为不符合预期。",
        {"first_ids": first_ids, "second_ids": second_ids},
    )


# ── (i) AsyncSqliteSaver 落盘 + 跨进程 aget_state ──────────────────────────
async def _probe_i() -> tuple[str, str, dict[str, Any]]:
    try:
        from langgraph.checkpoint.sqlite import AsyncSqliteSaver
    except ImportError:  # pragma: no cover - 兼容 3.1 以前布局
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver  # type: ignore[no-redef]
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import interrupt

    class SqliteState(TypedDict):
        value: int

    async def step(state: SqliteState) -> dict[str, Any]:
        answer = interrupt({"kind": "spike-i"})
        return {"value": int(answer)}

    with tempfile.TemporaryDirectory(prefix="spike-lg-sqlite-") as tmp:
        db_path = Path(tmp) / "checkpoints.db"
        config = {"configurable": {"thread_id": "spike-i"}}
        async with AsyncSqliteSaver.from_conn_string(str(db_path)) as saver:
            builder = StateGraph(SqliteState)
            builder.add_node("step", step)
            builder.add_edge(START, "step")
            builder.add_edge("step", END)
            graph = builder.compile(checkpointer=saver)
            async for _ in graph.astream({"value": 0}, config=config, stream_mode="updates"):
                pass
            parent_state = await graph.aget_state(config)

        sub_code = """
import asyncio, json
from typing import TypedDict
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
try:
    from langgraph.checkpoint.sqlite import AsyncSqliteSaver
except ImportError:
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

class S(TypedDict):
    value: int

async def step(state: S):
    return {"value": int(interrupt({"kind": "spike-i"}))}

async def main():
    async with AsyncSqliteSaver.from_conn_string(__DB__) as saver:
        b = StateGraph(S)
        b.add_node("step", step)
        b.add_edge(START, "step")
        b.add_edge("step", END)
        g = b.compile(checkpointer=saver)
        snap = await g.aget_state({"configurable": {"thread_id": "spike-i"}})
        state = {"next": list(snap.next), "values": dict(snap.values)}
        print("SPIKE_STATE", json.dumps(state, ensure_ascii=False))

asyncio.run(main())
""".replace("__DB__", repr(str(db_path)))
        proc = subprocess.run(
            [sys.executable, "-c", sub_code],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        subprocess_state: dict[str, Any] = {}
        for line in proc.stdout.splitlines():
            if line.startswith("SPIKE_STATE "):
                subprocess_state = json.loads(line[len("SPIKE_STATE ") :])
        passed = (
            db_path.exists()
            and list(parent_state.next) == ["step"]
            and subprocess_state.get("next") == ["step"]
        )
        return (
            "PASS" if passed else "FAIL",
            "AsyncSqliteSaver 落盘成功；独立子进程连接同一 checkpoints.db 后 aget_state 可复现 "
            "中断节点 next。"
            if passed
            else "跨进程检查点读取不符合预期。",
            {
                "db_exists": db_path.exists(),
                "db_size": db_path.stat().st_size if db_path.exists() else 0,
                "parent_next": list(parent_state.next),
                "subprocess_next": subprocess_state.get("next"),
                "subprocess_stdout": proc.stdout[-500:],
                "subprocess_stderr": proc.stderr[-500:],
            },
        )


# ── (j) Q5 LangChain 内置摘要阈值/载荷可配置性 ────────────────────────────
async def _probe_j() -> tuple[str, str, dict[str, Any]]:
    summary_cls: Any = None
    import_paths: list[str] = []
    for path in (
        "langchain.agents.middleware.summarization",
        "langchain.agents.middleware",
        "langchain.middleware.summarization",
    ):
        import_paths.append(path)
        try:
            module = import_module(path)
        except Exception:  # noqa: BLE001 - 逐个尝试可选导入路径
            continue
        summary_cls = getattr(module, "SummarizationMiddleware", None)
        if summary_cls is not None:
            break

    if summary_cls is None:
        return (
            "PENDING",
            "待实证：当前安装的 langchain 版本未找到 SummarizationMiddleware，"
            "无法确认阈值可配置性。",
            {"import_paths": import_paths},
        )

    signature = inspect.signature(summary_cls.__init__)
    params = {
        name: {
            "default": (
                repr(param.default)
                if param.default is not inspect.Parameter.empty
                else "<required>"
            ),
            "annotation": str(param.annotation),
        }
        for name, param in signature.parameters.items()
        if name != "self"
    }
    for info in params.values():
        if len(info["default"]) > 200:
            info["default"] = info["default"][:200] + "...<truncated>"
        if len(info["annotation"]) > 400:
            info["annotation"] = info["annotation"][:400] + "...<truncated>"

    names = set(params)
    trigger_ann = str(signature.parameters["trigger"].annotation) if "trigger" in names else ""
    keep_ann = str(signature.parameters["keep"].annotation) if "keep" in names else ""
    has_fraction_trigger = "fraction" in trigger_ann
    has_fraction_keep = "fraction" in keep_ann
    has_message_keep = "messages" in keep_ann
    has_multi_keep = "list" in keep_ann and "keep" in names
    has_turn_policy = "turn" in keep_ann or any("turn" in n for n in names)
    has_configurable_prompt = "summary_prompt" in names
    has_custom_summarizer = "summarizer" in names
    source = ""
    try:
        source = inspect.getsource(summary_cls)
    except (OSError, TypeError):
        source = "<源码不可读>"
    source_mentions_compact_events = "compact_start" in source or "compact_done" in source

    doc = summary_cls.__init__.__doc__ or ""
    keep_doc_supports_single = "Does not support multiple values" in doc
    fraction_basis_is_model_window = "max input tokens" in doc

    # 达标要求：80% 触发 + 55% 目标 + 6 轮保留 + compact_* 载荷，四项全满足。
    passed = (
        has_fraction_trigger
        and has_fraction_keep
        and has_turn_policy
        and source_mentions_compact_events
    )
    if passed:
        conclusion = "达标：内置摘要可配置 80%/55%/6 轮口径且能发 compact_* 事件，可继续使用。"
    else:
        conclusion = (
            "不达标 → 回退自研 compact 节点：内置摘要支持 trigger=('fraction', 0.8) 触发"
            f"（={has_fraction_trigger}）、keep=('fraction', 0.55) 目标（={has_fraction_keep}），"
            f"但 fraction 以模型 profile 的 max input tokens 为基准"
            f"（={fraction_basis_is_model_window}），非本项目 window_tokens=128000；"
            "保留策略仅接受单个 ContextSize"
            f"（多值不支持={keep_doc_supports_single}），只有 messages/tokens/fraction "
            f"三种单位，无「轮次(6 轮)」口径（={has_turn_policy}）；"
            f"摘要提示词可配置={has_configurable_prompt}、"
            f"可替换 summarizer={has_custom_summarizer}，"
            "但中间件不发射 compact_start/compact_done"
            f"（源码命中={source_mentions_compact_events}），摘要文本改为替换消息历史"
            "而非写入 summary+summary_upto 投影，事件快照与 D4 口径无法对齐。"
        )
    return (
        "PASS" if passed else "PARTIAL",
        conclusion,
        {
            "class": f"{summary_cls.__module__}.{summary_cls.__name__}",
            "signature_params": params,
            "has_fraction_trigger": has_fraction_trigger,
            "has_fraction_keep": has_fraction_keep,
            "has_message_keep": has_message_keep,
            "has_multiple_keep_values": has_multi_keep,
            "keep_doc_supports_single_value_only": keep_doc_supports_single,
            "fraction_basis_is_model_max_input_tokens": fraction_basis_is_model_window,
            "has_turn_based_policy": has_turn_policy,
            "has_configurable_prompt": has_configurable_prompt,
            "has_custom_summarizer": has_custom_summarizer,
            "source_mentions_compact_events": source_mentions_compact_events,
            "source_head": source[:2500],
        },
    )


async def _collect_evidence() -> tuple[list[Evidence], dict[str, str]]:
    """顺序执行全部探针，返回结论与版本信息。"""
    probes: list[tuple[str, str, ProbeFn]] = [
        ("a", "StateGraph 基础循环 + get_stream_writer", _probe_a),
        ("b", "interrupt 首句 + Command 恢复幂等", _probe_b_c),
        ("c", "astream v2 StreamPart 形状与 __interrupt__ 位置", _probe_b_c),
        ("d", "astream_events v3 原始通道载荷/投影", _probe_d),
        ("e", "AIMessageChunk 文本/reasoning/usage 块形态", _probe_e),
        ("f", "JSON Schema dict → StructuredTool → 四家 bind_tools + Fake", _probe_f),
        ("g", "tool_call_chunks 分片累加", _probe_g),
        ("h", "hydrate 与 add_messages id 去重", _probe_h),
        ("i", "AsyncSqliteSaver 落盘与跨进程 aget_state", _probe_i),
        ("j", "Q5 LangChain 内置摘要阈值/载荷可配置性", _probe_j),
    ]
    results: list[Evidence] = []
    for key, title, probe in probes:
        results.append(await _run_probe(key, title, probe))

    versions: dict[str, str] = {"python": sys.version.split()[0]}
    for package in (
        "langgraph",
        "langgraph-checkpoint",
        "langgraph-checkpoint-sqlite",
        "langchain",
        "langchain-core",
        "langchain-anthropic",
        "langchain-openai",
        "langchain-mcp-adapters",
        "pydantic",
    ):
        versions[package] = _package_version(package)
    return results, versions


def _api_versions_for(key: str, versions: dict[str, str]) -> str:
    """按探针键返回相关 API 包版本标注。"""
    mapping: dict[str, tuple[str, ...]] = {
        "a": ("langgraph", "langchain-core"),
        "b": ("langgraph", "langchain-core"),
        "c": ("langgraph", "langchain-core"),
        "d": ("langgraph", "langchain-core"),
        "e": ("langchain-core", "langchain-anthropic"),
        "f": ("langchain-core", "langchain-anthropic", "langchain-openai"),
        "g": ("langchain-core",),
        "h": ("langgraph", "langchain-core"),
        "i": ("langgraph", "langgraph-checkpoint-sqlite"),
        "j": ("langchain",),
    }
    packages = mapping.get(key, ("langgraph", "langchain-core"))
    return "，".join(f"`{name}` {versions.get(name, 'unknown')}" for name in packages)


def _render_report(evidence: list[Evidence], versions: dict[str, str]) -> str:
    """把实证结果渲染为 Markdown 报告。"""
    lines = [
        "# LangGraph / LangChain 框架 API 实证报告（T01）",
        "",
        "> 由 `scripts/spike_langgraph_api.py` 在本地实际运行生成；结论只覆盖下表版本。",
        "> `PASS` = 本地实证通过；`PARTIAL` = 部分实证（缺密钥/网络或口径不达标）；"
        "`PENDING` = 未能实证（原因见各项 details）；`FAIL` = 实证未通过。",
        "",
        "## 版本基线（实测）",
        "",
        "| 包 | 版本 |",
        "|----|------|",
    ]
    lines.extend(f"| `{name}` | {version} |" for name, version in versions.items())
    lines.extend(
        [
            "",
            "## 结论总览",
            "",
            "| 项 | 内容 | 状态 | 结论 |",
            "|----|------|------|------|",
        ]
    )
    for item in evidence:
        conclusion = item.conclusion.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| ({item.key}) | {item.title} | {item.status} | {conclusion} |")

    for item in evidence:
        lines.extend(
            [
                "",
                f"## ({item.key}) {item.title}",
                "",
                f"- 状态：**{item.status}**",
                f"- API 版本：{_api_versions_for(item.key, versions)}",
                f"- 结论：{item.conclusion}",
                "- 实证细节：",
                "",
                "```json",
                json.dumps(item.details, ensure_ascii=False, indent=2),
                "```",
            ]
        )

    q5 = next((item for item in evidence if item.key == "j"), None)
    if q5 is None:
        decision = "待实证（未执行 Q5 探针），暂按回退自研 compact 节点执行。"
    elif q5.status == "PENDING":
        decision = "待实证；按保守口径暂按回退自研 compact 节点执行，待依赖可用后重跑探针。"
    elif "回退" in q5.conclusion:
        decision = "**回退自研 compact 节点**（LangChain 内置摘要不满足 80%/55%/6 轮口径）。"
    else:
        decision = "**采用 LangChain 内置摘要**（阈值/载荷满足旧版口径）。"
    lines.extend(
        [
            "",
            "## Q5 二选一结论（必填）",
            "",
            decision,
            "",
            "该结论由探针 (j) 的实际签名/源码实证得出；如需切换方案须回写设计文档 §2.3/§2.9。"
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    """脚本入口：收集证据、渲染报告、可选落盘。"""
    parser = argparse.ArgumentParser(description="T01 LangGraph/LangChain API 实证")
    parser.add_argument("--out", type=Path, default=None, help="报告输出路径（Markdown）")
    parser.add_argument("--strict", action="store_true", help="存在 PENDING/FAIL 时返回 1")
    args = parser.parse_args()

    evidence, versions = asyncio.run(_collect_evidence())
    report = _render_report(evidence, versions)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
    print(report)
    if args.strict and any(item.status in {"PENDING", "FAIL"} for item in evidence):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
