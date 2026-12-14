"""LLMProvider 抽象基类：定义统一接口 + 简化版重试。

这是「统一接入层」的核心契约：上层（Agent 循环）只面向这个接口编程，
不关心底层到底是 DeepSeek、OpenAI，还是某个 OpenAI 兼容网关。

子类只需要实现两件事：
1. ``chat(...)``        —— 发起一次（非流式）请求，返回归一化的 ``LLMResponse``
2. ``get_default_model()`` —— 返回默认模型名

流式 ``chat_stream`` 和重试 ``chat_with_retry`` 都已在基类实现好，
子类可以只覆写 ``chat`` 就能跑，也可以覆写 ``chat_stream`` 做真正的流式。
"""
from __future__ import annotations

import asyncio
import random
from abc import ABC, abstractmethod
from typing import Any, Awaitable, Callable

from .types import LLMResponse

# 回调类型别名：接收一段文本，可能是 async 函数
DeltaCallback = Callable[[str], Awaitable[None] | None]


class LLMProvider(ABC):
    """所有厂商后端的共同基类。"""

    # 重试的等待时间（秒），依次尝试，指数递增
    _RETRY_DELAYS = (1.0, 2.0, 4.0)

    # 这些 HTTP 状态码视为「暂时性错误」，值得重试
    _RETRYABLE_STATUS_CODES = frozenset({408, 429})

    # 错误文本里出现这些关键词 → 可能是暂时性错误（可重试）
    _TRANSIENT_MARKERS = (
        "429", "rate limit", "500", "502", "503", "504", "overloaded",
        "timeout", "timed out", "connection", "server error",
        "temporarily unavailable", "速率限制",
    )

    # 错误文本里出现这些关键词 → 是欠费/配额/认证问题（重试没用）
    _NON_RETRYABLE_MARKERS = (
        "insufficient_quota", "quota", "billing", "payment_required",
        "insufficient_balance", "credit", "invalid api key", "unauthorized",
        "authentication",
    )

    def __init__(
        self,
        api_key: str | None = None,
        api_base: str | None = None,
        *,
        provider_name: str,
    ) -> None:
        self.api_key = api_key
        self.api_base = api_base
        self.provider_name = provider_name

    # ---------- 子类必须实现的抽象方法 ----------

    @abstractmethod
    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        reasoning_effort: str | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> LLMResponse:
        """发起一次对话请求。

        参数 ``messages`` / ``tools`` 已经是 OpenAI 风格的字典列表，
        由上层在调用前转换好。返回归一化的 LLMResponse。
        """
        ...

    @abstractmethod
    def get_default_model(self) -> str:
        """返回该 provider 的默认模型名。"""
        ...

    # ---------- 基类已实现的：流式与重试 ----------

    async def chat_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        reasoning_effort: str | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        on_content_delta: DeltaCallback | None = None,
        on_thinking_delta: DeltaCallback | None = None,
        on_tool_call_delta: Callable[[dict[str, Any]], Awaitable[None] | None] | None = None,
    ) -> LLMResponse:
        """流式对话。

        默认实现：退化成非流式（调一次 ``chat``），把整段结果当作一次 delta 回调。
        真正支持流式的 provider 会覆写这个方法，逐段调用 ``on_content_delta`` 等回调。
        """
        resp = await self.chat(
            messages=messages, tools=tools, model=model, max_tokens=max_tokens,
            temperature=temperature, reasoning_effort=reasoning_effort,
            tool_choice=tool_choice,
        )
        if on_content_delta and resp.content and resp.finish_reason != "error":
            await on_content_delta(resp.content)
        return resp

    async def chat_with_retry(self, **kwargs: Any) -> LLMResponse:
        """带重试的非流式请求。"""
        return await self._run_with_retry(self.chat, kwargs)

    async def chat_stream_with_retry(self, **kwargs: Any) -> LLMResponse:
        """带重试的流式请求。"""
        # 流式一旦已经吐出内容，再出错就不重试了，避免向用户重复输出。
        emitted = False
        original = kwargs.get("on_content_delta")

        async def _guard(text: str) -> None:
            nonlocal emitted
            emitted = True
            if original:
                await original(text)

        if original is not None:
            kwargs["on_content_delta"] = _guard
        return await self._run_with_retry(self.chat_stream, kwargs)

    # ---------- 重试与错误分类（简化版，子类无需关心） ----------

    @classmethod
    def _is_arrearage(cls, resp: LLMResponse) -> bool:
        """判断是不是「欠费/配额/认证」类错误（这类重试也没用）。"""
        text = (resp.content or "").lower()
        return any(marker in text for marker in cls._NON_RETRYABLE_MARKERS)

    @classmethod
    def _is_transient(cls, resp: LLMResponse) -> bool:
        """判断错误是不是「暂时性」的、值得重试。"""
        # 1) 显式标记优先
        if resp.error_should_retry is not None:
            return bool(resp.error_should_retry)
        # 2) HTTP 状态码：429/5xx 可重试，但欠费类例外
        if resp.error_status_code is not None:
            code = resp.error_status_code
            if code in cls._RETRYABLE_STATUS_CODES or code >= 500:
                return not cls._is_arrearage(resp)
        # 3) 结构化错误类别
        if resp.error_kind in ("timeout", "connection", "rate_limit", "server_error"):
            return not cls._is_arrearage(resp)
        # 4) 兜底：扫错误文本
        text = (resp.content or "").lower()
        if any(marker in text for marker in cls._NON_RETRYABLE_MARKERS):
            return False
        return any(marker in text for marker in cls._TRANSIENT_MARKERS)

    async def _run_with_retry(
        self,
        call: Callable[..., Awaitable[LLMResponse]],
        kwargs: dict[str, Any],
    ) -> LLMResponse:
        """执行一次调用，失败则按退避策略重试。"""
        response = await call(**kwargs)
        if response.finish_reason != "error":
            return response
        for delay in self._RETRY_DELAYS:
            if not self._is_transient(response):
                return response
            await asyncio.sleep(delay * random.uniform(0.5, 1.0))
            response = await call(**kwargs)
            if response.finish_reason != "error":
                return response
        return response
