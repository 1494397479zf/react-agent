"""消息模型：Agent 循环内部统一使用的消息结构。

循环内部用这个 ``Message`` 表示四种角色（system / user / assistant / tool），
到真正调模型前，再通过 ``to_llm_message()`` 转成 OpenAI 风格的字典。
**这个转换就是「循环层 ↔ 接入层」的唯一边界**——两边互不感知对方细节。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from ..llm.types import ToolCallRequest, Usage


class Role(str, Enum):
    """消息角色。"""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass
class Message:
    """一条消息。

    不同角色用到的字段不同：
    - system / user   ：只用 ``content``
    - assistant       ：``content`` + 可能有的 ``tool_calls`` / ``reasoning_content`` / ``usage`` / ``stop_reason``
    - tool            ：``content`` + ``tool_call_id`` / ``tool_name`` / ``is_error``
    """

    role: Role
    content: str | None = None

    # —— assistant 专用字段 ——
    tool_calls: list[ToolCallRequest] | None = None
    reasoning_content: str | None = None   # 思维链（DeepSeek reasoner）
    stop_reason: str | None = None         # stop / length / tool_calls / error ...
    usage: Usage | None = None

    # —— tool 专用字段 ——
    tool_call_id: str | None = None
    tool_name: str | None = None
    is_error: bool = False

    timestamp: float = field(default_factory=time.time)

    # ---- 便捷构造方法 ----
    @classmethod
    def system(cls, content: str) -> "Message":
        return cls(Role.SYSTEM, content=content)

    @classmethod
    def user(cls, content: str) -> "Message":
        return cls(Role.USER, content=content)

    @classmethod
    def tool(cls, content: str, tool_call_id: str, tool_name: str, is_error: bool = False) -> "Message":
        return cls(Role.TOOL, content=content, tool_call_id=tool_call_id,
                   tool_name=tool_name, is_error=is_error)

    def to_llm_message(self) -> dict[str, Any]:
        """转成 OpenAI 风格的消息字典，交给接入层。

        注意几个协议细节：
        - tool 消息必须带 ``tool_call_id``，用来和之前的工具调用对上号。
        - assistant 消息一旦带 ``tool_calls``，``content`` 必须是 None。
        - reasoning_content 原样透传（DeepSeek 需要）。
        """
        if self.role == Role.TOOL:
            return {
                "role": "tool",
                "tool_call_id": self.tool_call_id,
                "content": self.content or "",
            }

        if self.role == Role.ASSISTANT:
            if self.tool_calls:
                msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [tc.to_openai_tool_call() for tc in self.tool_calls],
                }
            else:
                msg = {"role": "assistant", "content": self.content or ""}
            if self.reasoning_content is not None:
                msg["reasoning_content"] = self.reasoning_content
            return msg

        # system / user 都是简单的一行
        return {"role": self.role.value, "content": self.content or ""}
