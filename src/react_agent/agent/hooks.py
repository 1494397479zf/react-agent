"""Hook（扩展点）的上下文与返回类型定义。

Hook 是「不侵入核心循环、又能插一脚」的扩展机制：
- ``before_tool_call``：工具执行前拦截（权限控制就挂在这里）
- ``after_tool_call`` ：工具执行后改写结果
- ``finish_turn``      ：一轮结束后决定「继续 or 结束」
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from .messages import Message
from .tools import ToolResult


@dataclass
class BeforeToolCallContext:
    """``before_tool_call`` 的入参。"""

    message: Message          # 触发这次工具调用的 assistant 消息
    tool_call_id: str
    tool_name: str
    args: Any                 # 已经校验过的参数
    messages: list[Message]   # 当前完整上下文


@dataclass
class BeforeToolCallResult:
    """``before_tool_call`` 的返回：可以拦截这次工具执行。"""

    block: bool = False        # True = 阻止执行
    reason: str = ""           # 阻止原因（会作为错误结果返回给模型）
    terminate: bool = False    # 阻止后是否终止本轮


@dataclass
class AfterToolCallContext:
    """``after_tool_call`` 的入参。"""

    message: Message
    tool_call_id: str
    tool_name: str
    args: Any
    result: ToolResult
    is_error: bool


@dataclass
class AfterToolCallResult:
    """``after_tool_call`` 可以覆写工具结果的部分字段（None 表示不改）。"""

    content: str | None = None
    is_error: bool | None = None
    terminate: bool | None = None


@dataclass
class TurnContext:
    """``finish_turn`` 的入参。"""

    message: Message
    tool_results: list[Message]
    messages: list[Message]


# finish_turn 的返回值：continue = 再来一轮，end = 结束
TurnDecision = Literal["continue", "end"]
