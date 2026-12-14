"""工具（Tool）、工具结果（ToolResult）的定义，以及极简工具注册表。

「工具」= 模型能调用的一段能力，三要素：
- ``name`` / ``description`` / ``parameters``：用来生成给模型看的 JSON Schema
- ``execute(...)``：真正干活的函数

「参数」用一个 pydantic 模型类来表达结构，之后用 ``model_json_schema()``
自动生成 JSON Schema，避免手写 schema 出错。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from pydantic import BaseModel

# 工具执行时的「进度回调」：接收一段文本，可能是 async 函数
UpdateCallback = Callable[[str], Awaitable[None] | None]


@dataclass
class ToolResult:
    """工具执行结果。三块内容职责不同（这是关键设计）：

    - ``content``           ：给模型看的文本（模型只会看到这个）
    - ``details``           ：给 UI / 日志看的额外信息（不进模型上下文）
    - ``structured_content``：给程序看的结构化结果（比如评测时用，也不进模型上下文）
    """

    content: str
    details: Any = None
    structured_content: Any = None
    is_error: bool = False
    terminate: bool = False   # 置 True 表示「本轮执行完就停」

    @classmethod
    def error(cls, message: str) -> "ToolResult":
        """快捷构造一个错误结果。"""
        return cls(content=message, is_error=True)


class Tool:
    """一个工具的定义。"""

    def __init__(
        self,
        name: str,
        description: str,
        parameters: type[BaseModel],
        *,
        label: str | None = None,
        execute: Callable[..., Awaitable[ToolResult]] | None = None,
        execution_mode: str = "parallel",   # parallel / sequential
    ) -> None:
        self.name = name
        self.label = label or name
        self.description = description
        self.parameters = parameters          # pydantic 模型「类」（不是实例）
        self.execution_mode = execution_mode
        self._execute = execute               # async 执行函数

    def json_schema(self) -> dict[str, Any]:
        """生成该工具的 JSON Schema。"""
        return self.parameters.model_json_schema()

    def validate(self, arguments: Any) -> BaseModel:
        """把模型给的参数校验成 pydantic 实例；校验失败会抛异常。"""
        if arguments is None:
            arguments = {}
        if isinstance(arguments, str):          # 模型有时把参数包成 JSON 字符串
            arguments = json.loads(arguments) if arguments.strip() else {}
        return self.parameters.model_validate(arguments)

    async def execute(
        self,
        tool_call_id: str,
        params: BaseModel,
        on_update: UpdateCallback | None = None,
    ) -> ToolResult:
        """执行工具。``params`` 是已经 ``validate`` 过的参数实例。"""
        if self._execute is None:
            return ToolResult.error(f"工具 {self.name} 没有实现 execute")
        return await self._execute(tool_call_id, params, on_update)


class ToolRegistry:
    """极简工具注册表：本质是 name -> Tool 的映射。

    注意：这里只做「注册与查找」，不做「自动发现」。工具都是显式注册进来的，
    这样最简单、最可控（自动发现属于扩展能力，见设计文档的「非目标」）。
    """

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> Tool:
        if tool.name in self._tools:
            raise ValueError(f"工具已注册: {tool.name}")
        self._tools[tool.name] = tool
        return tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def all(self) -> list[Tool]:
        return list(self._tools.values())

    def openai_schemas(self) -> list[dict[str, Any]]:
        """把所有工具转成 OpenAI function 格式列表，直接塞进请求的 tools 参数。"""
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.json_schema(),
                },
            }
            for t in self._tools.values()
        ]
