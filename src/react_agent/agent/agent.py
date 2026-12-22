"""Agent：有状态的 Agent 壳，把 run_loop 包装成易用的类。

``run_loop`` 是「纯逻辑」——无状态、只管把一次循环跑完；
``Agent`` 是「有状态」——它持有消息历史、工具注册表、模型配置、hook 和事件监听器，
对外提供 ``prompt()`` 等易用入口。

一句话：loop 管「怎么跑」，Agent 管「记住什么、配置什么」。
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Awaitable, Callable

from ..llm.base import LLMProvider
from ..llm.registry import get_spec
from .loop import run_loop
from .memory import MemoryStore
from .messages import Message, Role
from .tools import Tool, ToolRegistry


def _resolve_context_window(provider: LLMProvider, model: str) -> int | None:
    """尝试从注册表里查出该模型的 context_window（查不到返回 None）。"""
    try:
        spec = get_spec(provider.provider_name)
        if spec is None:
            return None
        model_spec = spec.find_model(model)
        return model_spec.context_window if model_spec else None
    except Exception:
        return None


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
        max_context_tokens: int | None = None,
        reserve_tokens: int | None = None,
        keep_recent: int = 4,
        summarize_context: bool = True,
        before_tool_call: Callable[..., Awaitable[Any] | None] | None = None,
        after_tool_call: Callable[..., Awaitable[Any] | None] | None = None,
        finish_turn: Callable[..., Awaitable[str | None] | None] | None = None,
        memory: "MemoryStore | str | Path | None" = None,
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
        # 上下文管理：显式传了就用传入值；没传时尝试从注册表取模型 context_window
        self.max_context_tokens = max_context_tokens or _resolve_context_window(provider, self.model)
        self.reserve_tokens = reserve_tokens
        self.keep_recent = keep_recent
        self.summarize_context = summarize_context   # 超预算时是否用摘要压缩

        # hook（扩展点）
        self.before_tool_call = before_tool_call
        self.after_tool_call = after_tool_call
        self.finish_turn = finish_turn

        # 记忆：传 MemoryStore 或目录路径；传入后自动加载历史消息
        if isinstance(memory, (str, Path)):
            memory = MemoryStore(memory)
        self.memory: MemoryStore | None = memory

        # 消息历史 + 事件监听器（有记忆时从对话记忆里恢复）
        self.messages: list[Message] = memory.load_messages() if memory is not None else []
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
        # 记录本次调用前已有多少条消息（用于只把新增消息写入记忆）
        start_len = len(self.messages)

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
            max_context_tokens=self.max_context_tokens,
            reserve_tokens=self.reserve_tokens,
            keep_recent=self.keep_recent,
            summarize_context=self.summarize_context,
            before_tool_call=self.before_tool_call,
            after_tool_call=self.after_tool_call,
            finish_turn=self.finish_turn,
        )

        # 记忆：把本次新增的消息追加写入对话记忆（只追加，不改旧记录）
        if self.memory is not None:
            self.memory.append_messages(self.messages[start_len:])
        return self.messages

    def reset(self) -> None:
        """清空内存中的对话历史（保留工具与配置；不影响磁盘上的记忆文件）。"""
        self.messages = []

    @property
    def final_answer(self) -> str | None:
        """返回最后一次 assistant 的正文（即最终答案），没有则返回 None。"""
        for message in reversed(self.messages):
            if message.role == Role.ASSISTANT and message.content:
                return message.content
        return None
