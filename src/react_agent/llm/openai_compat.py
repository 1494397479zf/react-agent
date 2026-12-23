"""OpenAI 兼容后端：真正发请求、解析返回、做流式累积的地方。

本项目唯一的后端实现。它通过 openai SDK（AsyncOpenAI）访问任何
OpenAI 兼容接口（DeepSeek、OpenAI、vLLM、硅基流动……），
把「厂商差异」全部消化在这个文件里，向上层返回统一的 LLMResponse。

为什么「一个后端就能屏蔽厂商差异」：
几乎所有厂商都提供 OpenAI 兼容的 /chat/completions 协议，差异只体现在
几个小地方（base_url、思维链开关怎么传、返回里有没有 reasoning_content 等）。
这些差异我们用注册表里的 ProviderSpec（spec）逐条处理掉。
"""
from __future__ import annotations

import json
from typing import Any

from openai import AsyncOpenAI

from .base import LLMProvider
from .registry import ProviderSpec
from .types import LLMResponse, ToolCallRequest, Usage


def _to_dict(obj: Any) -> Any:
    """把 openai SDK 返回的 pydantic 对象转成普通 dict。

    这样做的好处：无论 SDK 版本怎么变、无论厂商在响应里塞了什么额外字段，
    我们都能统一按「字典取值」的方式去读，代码更稳。
    """
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return obj


def _nested_int(obj: Any, path: tuple[str, ...]) -> int | None:
    """沿着 path 逐层取值并转成 int，取不到返回 None。

    比如 usage 里的缓存命中数藏在 usage.prompt_tokens_details.cached_tokens，
    不同厂商的字段路径不一样，这个函数负责安全地往里钻。
    """
    current = obj
    for key in path:
        if isinstance(current, dict):
            current = current.get(key)
        else:
            current = getattr(current, key, None)
        if current is None:
            return None
    try:
        return int(current)
    except (TypeError, ValueError):
        return None


class OpenAICompatProvider(LLMProvider):
    """OpenAI 兼容后端。DeepSeek 等厂商都只是它的一份 ProviderSpec 配置。"""

    def __init__(
        self,
        api_key: str | None = None,
        api_base: str | None = None,
        default_model: str = "gpt-4o",
        *,
        spec: ProviderSpec | None = None,
        extra_body: dict[str, Any] | None = None,
        provider_name: str = "openai_compat",
    ) -> None:
        super().__init__(api_key, api_base, provider_name=provider_name)
        self.default_model = default_model
        self.spec = spec                      # 厂商差异配置（见 registry.py）
        self.extra_body = extra_body or {}    # 用户想额外附加的请求体字段
        self._client: AsyncOpenAI | None = None  # 懒加载的客户端

    # ---------- 客户端（懒加载） ----------

    def _ensure_client(self) -> AsyncOpenAI:
        """懒加载客户端：第一次真正调用时才创建。

        客户端创建较慢（尤其 Windows 上），延迟到要用时再建，避免白开销。
        """
        if self._client is None:
            # base_url 优先用显式传入的，其次用 spec 里的默认值
            base_url = self.api_base or (self.spec.default_api_base if self.spec else None)
            self._client = AsyncOpenAI(
                api_key=self.api_key or "no-key",
                base_url=base_url,
                max_retries=0,  # 重试统一由基类管，不让 SDK 自己重试，避免重复
            )
        return self._client

    def get_default_model(self) -> str:
        return self.default_model

    # ---------- 组装请求参数（厂商差异的主要处理点） ----------

    def _build_kwargs(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        model: str | None,
        max_tokens: int,
        temperature: float,
        reasoning_effort: str | None,
        tool_choice: str | dict[str, Any] | None,
    ) -> dict[str, Any]:
        """把统一参数组装成发给 OpenAI 兼容接口的请求体（kwargs 字典）。"""
        model_name = model or self.default_model
        kwargs: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "max_tokens": max(1, max_tokens),
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice or "auto"

        # 思维链开关：不同厂商的传法不一样（这是「屏蔽差异」的典型例子）
        if reasoning_effort is not None:
            thinking_on = reasoning_effort.lower() not in ("none", "minimal")
            style = self.spec.thinking_style if self.spec else ""
            if style == "thinking_type":
                # DeepSeek / 火山引擎 等：往 extra_body 里塞 thinking 字段
                kwargs.setdefault("extra_body", {})["thinking"] = {
                    "type": "enabled" if thinking_on else "disabled"
                }
            elif thinking_on:
                # OpenAI 等：直接传顶层 reasoning_effort 参数
                kwargs["reasoning_effort"] = reasoning_effort

        # DeepSeek 专属坑：思维链模式下，历史 assistant 消息必须带
        # reasoning_content 字段（哪怕为空），否则接口返回 400。
        if self.spec and self.spec.name == "deepseek":
            for msg in kwargs["messages"]:
                if msg.get("role") == "assistant" and "reasoning_content" not in msg:
                    msg["reasoning_content"] = ""

        # 用户自定义的额外请求体字段最后合并，优先级最高
        if self.extra_body:
            kwargs.setdefault("extra_body", {}).update(self.extra_body)
        return kwargs

    # ---------- 非流式请求 ----------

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
        client = self._ensure_client()
        try:
            kwargs = self._build_kwargs(messages, tools, model, max_tokens,
                                        temperature, reasoning_effort, tool_choice)
            raw = await client.chat.completions.create(**kwargs)
            return self._parse(raw)
        except Exception as exc:  # 任何异常都转成 LLMResponse，不往上抛
            return self._handle_error(exc)

    # ---------- 流式请求 ----------

    async def chat_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        reasoning_effort: str | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        on_content_delta=None,
        on_thinking_delta=None,
        on_tool_call_delta=None,
    ) -> LLMResponse:
        client = self._ensure_client()
        try:
            kwargs = self._build_kwargs(messages, tools, model, max_tokens,
                                        temperature, reasoning_effort, tool_choice)
            kwargs["stream"] = True
            # 让最后一个 chunk 带上 usage（token 统计）
            kwargs["stream_options"] = {"include_usage": True}

            # 累积器：流式是一段段过来的，需要把它们拼回完整的回答
            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            tool_buffers: dict[int, dict[str, str]] = {}  # index -> {id,name,arguments}
            finish_reason = "stop"
            usage: Usage | None = None

            stream = await client.chat.completions.create(**kwargs)
            async for chunk in stream:
                data = _to_dict(chunk)
                choices = data.get("choices") or []

                # 最后一个 chunk 可能没有 choices，只带 usage
                if not choices:
                    if data.get("usage"):
                        usage = self._parse_usage(data["usage"])
                    continue

                choice = choices[0]
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
                delta = choice.get("delta") or {}

                # 正文增量
                text = delta.get("content")
                if text:
                    content_parts.append(text)
                    if on_content_delta:
                        await on_content_delta(text)

                # 思维链增量（DeepSeek reasoner 会返回 reasoning_content）
                reasoning = delta.get("reasoning_content")
                if reasoning:
                    reasoning_parts.append(reasoning)
                    if on_thinking_delta:
                        await on_thinking_delta(reasoning)

                # 工具调用增量：参数是分片下发的，按 index 拼到对应缓冲里
                for tc in delta.get("tool_calls") or []:
                    index = tc.get("index", 0)
                    buf = tool_buffers.setdefault(index, {"id": "", "name": "", "arguments": ""})
                    if tc.get("id"):
                        buf["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        buf["name"] = fn["name"]
                    if fn.get("arguments"):
                        buf["arguments"] += fn["arguments"]

            # 收尾：把工具调用缓冲转成 ToolCallRequest 列表
            tool_calls: list[ToolCallRequest] = []
            for buf in tool_buffers.values():
                tool_calls.append(ToolCallRequest(
                    id=buf["id"],
                    name=buf["name"],
                    arguments=_parse_arguments(buf["arguments"]),
                ))

            return LLMResponse(
                content="".join(content_parts) or None,
                tool_calls=tool_calls,
                finish_reason=finish_reason,
                usage=usage,
                reasoning_content="".join(reasoning_parts) or None,
            )
        except Exception as exc:
            return self._handle_error(exc)

    # ---------- 解析 ----------

    def _parse(self, response: Any) -> LLMResponse:
        """把非流式响应解析成 LLMResponse。"""
        data = _to_dict(response)
        choices = data.get("choices") or []
        if not choices:
            return LLMResponse.error("API 返回了空 choices", error_kind="empty")

        choice = choices[0]
        raw_message = choice.get("message") or {}
        message = _to_dict(raw_message)

        content = message.get("content")
        reasoning = message.get("reasoning_content")
        if reasoning is None:  # 兼容：有些 SDK 版本把该字段放在对象属性上
            reasoning = getattr(raw_message, "reasoning_content", None)
        finish_reason = choice.get("finish_reason") or "stop"

        tool_calls = []
        for tc in message.get("tool_calls") or []:
            fn = tc.get("function") or {}
            tool_calls.append(ToolCallRequest(
                id=tc.get("id") or "",
                name=fn.get("name") or "",
                arguments=_parse_arguments(fn.get("arguments", "{}")),
            ))

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=self._parse_usage(data.get("usage")),
            reasoning_content=reasoning if isinstance(reasoning, str) else None,
        )

    @staticmethod
    def _parse_usage(usage: Any) -> Usage | None:
        """解析 token 用量。"""
        if not usage:
            return None
        u = _to_dict(usage)
        # 缓存命中字段各家位置不同：OpenAI 在 prompt_tokens_details.cached_tokens，
        # DeepSeek 在顶层 prompt_cache_hit_tokens，有的在顶层 cached_tokens
        cache_read = None
        for path in (
            ("prompt_tokens_details", "cached_tokens"),
            ("prompt_cache_hit_tokens",),
            ("cached_tokens",),
        ):
            cache_read = _nested_int(u, path)
            if cache_read is not None:
                break
        total = u.get("total_tokens")
        return Usage(
            input_tokens=int(u.get("prompt_tokens") or 0),
            output_tokens=int(u.get("completion_tokens") or 0),
            total_tokens=int(total) if total is not None else None,
            cache_read_tokens=cache_read,
        )

    @staticmethod
    def _handle_error(exc: Exception) -> LLMResponse:
        """把异常翻译成 LLMResponse(finish_reason="error")，绝不向上抛。"""
        # 尽力从 SDK 异常里抠出有用信息
        status = getattr(exc, "status_code", None)
        body = getattr(exc, "body", None)
        if body is None:
            response = getattr(exc, "response", None)
            body = getattr(response, "text", None)

        detail = ""
        if isinstance(body, dict):
            detail = str(body.get("error") or body)[:500]
        elif body:
            detail = str(body)[:500]

        message = f"调用 LLM 出错: {detail or exc}"

        # 根据异常类型粗略判断错误类别，供重试逻辑使用
        name = type(exc).__name__.lower()
        kind: str | None = None
        if "timeout" in name:
            kind = "timeout"
        elif any(t in name for t in ("connect", "network")):
            kind = "connection"
        elif any(t in name for t in ("rate", "throttl")):
            kind = "rate_limit"
        elif status == 401 or any(t in name for t in ("auth", "unauthor")):
            kind = "authentication"

        return LLMResponse.error(
            message, error_kind=kind, error_status_code=status,
        )


def _parse_arguments(arguments: Any) -> Any:
    """把工具参数从 JSON 字符串解析成 dict（解析不了就原样返回）。"""
    if arguments is None:
        return {}
    if not isinstance(arguments, str):
        return arguments
    stripped = arguments.strip()
    if not stripped:
        return {}
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        return arguments  # 保留原始字符串，让上层校验时再报错
