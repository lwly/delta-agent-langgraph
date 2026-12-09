"""Token 粗估（Q5 回退后自研压缩节点的统一口径）。

本模块的「估算」指的是无需厂商 tokenizer 的客户端口径估算（CJK 1 token/字、
其余 3 chars/token、每条消息 +4、每个 tool_call +8），不是精确分词计数。

算法逐行平移旧版 ``delta_agent_core/llm/provider.py`` 的
``count_tokens_of`` / ``estimate_tokens_of``，预算与压缩共用同一口径。
"""

from __future__ import annotations

import re

from delta_agent_langgraph_shared import Message

_CJK_RE = re.compile(r"[\u3200-\u9FFF\uF900-\uFAFF]")


def count_tokens_of(text: str) -> int:
    """单段文本粗估：CJK 按字计 1 token，其余按 3 chars/token 向上取整。"""
    cjk = len(_CJK_RE.findall(text))
    return cjk + ((len(text) - cjk) + 2) // 3


class TokenEstimator:
    """预算/压缩共用的 token 估算器（无状态）。"""

    def estimate(self, text: str) -> int:
        """单段文本估算。"""
        return count_tokens_of(text)

    def estimate_messages(self, messages: list[Message]) -> int:
        """消息列表估算：每条 +4，每个 tool_call 的 arguments +8。"""
        total = 0
        for message in messages:
            total += 4 + count_tokens_of(message.content)
            for call in message.tool_calls or []:
                total += count_tokens_of(call.arguments) + 8
        return total
