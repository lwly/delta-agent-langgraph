"""ui —— CLI 渲染层（Rich 流式输出）。

本模块的「渲染」指的是事件流到终端的呈现，
不是事件落库（session/service.py），也不是确认交互（confirm_card.py）。
"""

from .renderer import StreamRenderer

__all__ = ["StreamRenderer"]
