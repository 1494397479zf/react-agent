"""Agent：有状态的 Agent 壳，把 run_loop 包装成易用的类。

``run_loop`` 是「纯逻辑」——无状态、只管把一次循环跑完；
``Agent`` 是「有状态」——它持有消息历史、工具注册表、模型配置、hook 和事件监听器，
对外提供 ``prompt()`` 等易用入口。

一句话：loop 管「怎么跑」，Agent 管「记住什么、配置什么」。
"""
from __future__ import annotations

import asyncio
from typing import Any, Awaitable, Callable

from ..llm.base import LLMProvider
from .loop import run_loop
from .messages import Message, Role
from .tools import Tool, ToolRegistry


class Agent:
    """一个可复用的 ReAct Agent。"""

    def __init__(
        self,
        provider: LLMProvider,
        *,
        tools: list[Tool] | None = None,
        system_prompt: str | None = None,
        model: str | None = None,
        reasoning_effort: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        max_steps: int = 20,
        before_tool_call: Callable[..., Awaitable[Any] | None] | None = None,
        after_tool_call: Callable[..., Awaitable[Any] | None] | None = None,
        finish_turn: Callable[..., Awaitable[str | None] | None] | None = None,
    ) -> None:
        self.provider = provider

        # 工具注册表：所有工具都登记在这里
        self.registry = ToolRegistry()
        for tool in tools or []:
            self.registry.register(tool)

        # 模型与运行配置
        self.system_prompt = system_prompt
        self.model = model or provider.get_default_model()
        self.reasoning_effort = reasoning_effort
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_steps = max_steps

        # hook（扩展点）
        self.before_tool_call = before_tool_call
        self.after_tool_call = after_tool_call
        self.finish_turn = finish_turn

        # 消息历史 + 事件监听器
        self.messages: list[Message] = []
        self._listeners: list[Callable[[Any], Awaitable[None] | None]] = []

    # ---------- 事件订阅 ----------

    def subscribe(self, listener: Callable[[Any], Awaitable[None] | None]) -> None:
        """订阅事件。listener 可以是普通函数或 async 函数（自动识别）。"""
        self._listeners.append(listener)

    async def _emit(self, event: Any) -> None:
        """把事件分发给所有监听器。"""
        for listener in self._listeners:
            result = listener(event)
            if asyncio.iscoroutine(result):   # 若是 async 函数，等待它完成
                await result

    # ---------- 工具注册 ----------

    def register_tool(self, tool: Tool) -> Tool:
        """动态注册一个工具。"""
        return self.registry.register(tool)

    # ---------- 运行 ----------

    async def prompt(self, text: str) -> list[Message]:
        """给定一条用户输入，跑一次完整的 ReAct 循环。

        返回整个对话的消息列表（含最终答案）。
        """
        # 首次对话时，把 system prompt 放到最前面
        if not self.messages and self.system_prompt:
            self.messages.append(Message.system(self.system_prompt))

        self.messages.append(Message.user(text))

        await run_loop(
            messages=self.messages,
            tools=self.registry.all(),
            provider=self.provider,
            emit=self._emit,
            model=self.model,
            reasoning_effort=self.reasoning_effort,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            max_steps=self.max_steps,
            before_tool_call=self.before_tool_call,
            after_tool_call=self.after_tool_call,
            finish_turn=self.finish_turn,
        )
        return self.messages

    def reset(self) -> None:
        """清空对话历史（保留工具与配置）。"""
        self.messages = []

    @property
    def final_answer(self) -> str | None:
        """返回最后一次 assistant 的正文（即最终答案），没有则返回 None。"""
        for message in reversed(self.messages):
            if message.role == Role.ASSISTANT and message.content:
                return message.content
        return None
