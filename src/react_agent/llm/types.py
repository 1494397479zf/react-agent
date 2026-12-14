"""接入层的归一化数据结构。

Agent 循环层只与这些类型打交道，永远不接触厂商协议。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCallRequest:
    """一次工具调用（归一化后的 OpenAI 风格）。"""

    id: str
    name: str
    arguments: Any

    def to_openai_tool_call(self) -> dict[str, Any]:
        args = (
            self.arguments
            if isinstance(self.arguments, str)
            else json.dumps(self.arguments, ensure_ascii=False)
        )
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": args},
        }


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int | None = None
    cache_read_tokens: int | None = None


@dataclass
class LLMResponse:
    """一次模型调用的归一化结果。

    ``chat*`` 永不抛异常：失败时返回 ``finish_reason="error"`` 并填充错误字段。
    """

    content: str | None
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    finish_reason: str = "stop"  # stop / length / tool_calls / error / aborted
    usage: Usage | None = None
    reasoning_content: str | None = None

    # 精简错误元数据
    error_kind: str | None = None  # timeout / connection / rate_limit / billing / ...
    error_status_code: int | None = None
    error_should_retry: bool | None = None

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)

    def should_execute_tools(self) -> bool:
        """只有可执行 finish_reason 下的工具调用才真正执行。"""
        if not self.has_tool_calls:
            return False
        return self.finish_reason in ("tool_calls", "function_call", "stop")

    @classmethod
    def error(
        cls,
        message: str,
        *,
        error_kind: str | None = None,
        error_status_code: int | None = None,
        error_should_retry: bool | None = None,
    ) -> "LLMResponse":
        return cls(
            content=message,
            finish_reason="error",
            error_kind=error_kind,
            error_status_code=error_status_code,
            error_should_retry=error_should_retry,
        )
