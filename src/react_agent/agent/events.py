"""事件协议：Agent 运行过程中对外发布的事件。

事件流就是「轨迹」——既是 UI / 汇报的展示源，也是将来评测的数据源。
每个事件是一个 dataclass，用 ``isinstance(event, XxxEvent)`` 来区分。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .messages import Message
from .tools import ToolResult


@dataclass
class AgentStart:
    """一次 agent 运行开始。"""


@dataclass
class AgentEnd:
    """一次 agent 运行结束，附上完整消息列表。"""

    messages: list[Message]


@dataclass
class TurnStart:
    """一轮（一次模型回复 + 它触发的所有工具执行）开始。"""


@dataclass
class TurnEnd:
    """一轮结束。"""

    message: Message
    tool_results: list[Message] = field(default_factory=list)


@dataclass
class MessageStart:
    """一条消息开始（system/user/assistant/tool 都会发）。"""

    message: Message


@dataclass
class MessageUpdate:
    """assistant 消息流式更新（正文/思维链每到一个分片发一次）。"""

    message: Message


@dataclass
class MessageEnd:
    """一条消息结束。"""

    message: Message


@dataclass
class ToolExecutionStart:
    """一个工具调用开始执行。"""

    tool_call_id: str
    tool_name: str
    args: Any


@dataclass
class ToolExecutionEnd:
    """一个工具调用执行结束。"""

    tool_call_id: str
    tool_name: str
    result: ToolResult
    is_error: bool
    duration_ms: float | None = None


@dataclass
class ContextTrimmed:
    """上下文超出预算、被裁剪掉了一部分旧消息。"""

    removed_messages: int      # 裁掉了多少条消息
    messages_before: int       # 裁剪前消息总数
    messages_after: int        # 裁剪后消息总数
    tokens_before: int         # 裁剪前估算 token
    tokens_after: int          # 裁剪后估算 token


# 所有事件类型的联合（供类型标注用）
AgentEvent = (
    AgentStart | AgentEnd | TurnStart | TurnEnd
    | MessageStart | MessageUpdate | MessageEnd
    | ToolExecutionStart | ToolExecutionEnd | ContextTrimmed
)
