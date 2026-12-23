"""LLM 接入层测试（不花 API）：注册表、工厂、参数组装、响应解析、流式累积、重试。

运行：
    .venv/Scripts/python.exe tests/test_llm.py
"""
from __future__ import annotations

import asyncio

from react_agent.llm.base import LLMProvider
from react_agent.llm.factory import get_provider
from react_agent.llm.openai_compat import OpenAICompatProvider, _parse_arguments
from react_agent.llm.registry import get_spec
from react_agent.llm.types import LLMResponse, ToolCallRequest, Usage


class FakeStream:
    """异步迭代的假流式响应。"""

    def __init__(self, chunks: list[dict]) -> None:
        self._chunks = list(chunks)
        self._i = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._i >= len(self._chunks):
            raise StopAsyncIteration
        chunk = self._chunks[self._i]
        self._i += 1
        return chunk


class FakeCompletions:
    def __init__(self, result=None, exc: Exception | None = None) -> None:
        self.result = result
        self.exc = exc
        self.kwargs: dict | None = None
        self.calls = 0

    async def create(self, **kwargs):
        self.calls += 1
        self.kwargs = kwargs
        if self.exc is not None:
            raise self.exc
        return self.result


class FakeClient:
    def __init__(self, result=None, exc: Exception | None = None) -> None:
        self.chat = type("Chat", (), {})()
        self.chat.completions = FakeCompletions(result, exc)


class ChatOnlyProvider(LLMProvider):
    """只实现 chat 的最小 provider，用于测试基类默认行为。"""

    def __init__(self, script: list[LLMResponse]) -> None:
        super().__init__(provider_name="stub")
        self.script = list(script)
        self.calls = 0
        self._RETRY_DELAYS = (0, 0, 0)

    def get_default_model(self) -> str:
        return "stub-model"

    async def chat(self, messages, **kwargs) -> LLMResponse:
        self.calls += 1
        return self.script.pop(0)


async def main() -> None:
    # ---- 1. 注册表 ----
    spec = get_spec("deepseek")
    assert spec is not None
    assert spec.env_key == "DEEPSEEK_API_KEY"
    assert spec.default_api_base == "https://api.deepseek.com"
    assert spec.thinking_style == "thinking_type"
    assert spec.find_model("deepseek-v4-flash").context_window == 1_000_000
    assert spec.find_model("deepseek-flash").id == "deepseek-v4-flash"  # 别名
    assert spec.find_model("not-a-model") is None
    assert get_spec("unknown-provider") is None

    # ---- 2. 工厂 ----
    provider = get_provider("deepseek", api_key="test-key", api_base="http://localhost:1", model="test-model")
    assert isinstance(provider, OpenAICompatProvider)
    assert provider.api_key == "test-key"
    assert provider.api_base == "http://localhost:1"
    assert provider.get_default_model() == "test-model"
    assert provider.spec is not None and provider.spec.name == "deepseek"
    try:
        get_provider("no-such-provider")
        raise AssertionError("未知 provider 应报错")
    except ValueError as exc:
        assert "未知的 provider" in str(exc)

    # ---- 3. 归一化类型 ----
    tc = ToolCallRequest(id="c1", name="calc", arguments={"a": 1})
    payload = tc.to_openai_tool_call()
    assert payload["id"] == "c1" and payload["function"]["name"] == "calc"
    assert '"a": 1' in payload["function"]["arguments"]
    resp_ok = LLMResponse(content="x", finish_reason="tool_calls",
                          tool_calls=[tc])
    assert resp_ok.has_tool_calls and resp_ok.should_execute_tools()
    assert not LLMResponse(content="x", finish_reason="length", tool_calls=[tc]).should_execute_tools()
    err = LLMResponse.error("boom", error_kind="timeout")
    assert err.finish_reason == "error" and err.error_kind == "timeout"
    assert _parse_arguments('{"k": 2}') == {"k": 2}
    assert _parse_arguments("not json") == "not json"
    assert _parse_arguments("") == {}

    # ---- 4. 请求参数组装（DeepSeek 差异）----
    full_spec = get_spec("deepseek")
    p = OpenAICompatProvider(api_key="k", default_model="deepseek-v4-flash",
                             spec=full_spec, provider_name="deepseek")
    messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]
    tools = [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {}}}]
    kwargs = p._build_kwargs(messages, tools, None, 100, 0.5, "high", None)
    assert kwargs["model"] == "deepseek-v4-flash"
    assert kwargs["max_tokens"] == 100 and kwargs["temperature"] == 0.5
    assert kwargs["tools"] == tools and kwargs["tool_choice"] == "auto"
    assert kwargs["extra_body"]["thinking"]["type"] == "enabled"
    assert kwargs["messages"][1]["reasoning_content"] == "", "DeepSeek 历史 assistant 需回填 reasoning_content"
    kwargs_off = p._build_kwargs([], None, None, 1, 0.5, "none", None)
    assert kwargs_off["extra_body"]["thinking"]["type"] == "disabled"
    assert kwargs_off["max_tokens"] == 1
    # 非 DeepSeek（无 spec）：reasoning_effort 直接走顶层参数
    plain = OpenAICompatProvider(default_model="gpt-x", spec=None, provider_name="openai")
    kwargs_plain = plain._build_kwargs([], None, "gpt-x", 50, 0.7, "high", None)
    assert kwargs_plain["reasoning_effort"] == "high"

    # ---- 5. 非流式响应解析（_parse）+ usage ----
    raw_response = {
        "choices": [{
            "message": {
                "content": "答案",
                "reasoning_content": "思考过程",
                "tool_calls": [{
                    "id": "call_1",
                    "function": {"name": "calculator", "arguments": '{"expression": "1+1"}'},
                }],
            },
            "finish_reason": "tool_calls",
        }],
        "usage": {
            "prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20,
            "prompt_tokens_details": {"cached_tokens": 4},
        },
    }
    parsed = p._parse(raw_response)
    assert parsed.content == "答案" and parsed.reasoning_content == "思考过程"
    assert parsed.finish_reason == "tool_calls"
    assert parsed.tool_calls[0].name == "calculator"
    assert parsed.tool_calls[0].arguments == {"expression": "1+1"}
    assert parsed.usage.input_tokens == 12 and parsed.usage.output_tokens == 8
    assert parsed.usage.total_tokens == 20 and parsed.usage.cache_read_tokens == 4
    empty = p._parse({"choices": []})
    assert empty.finish_reason == "error" and empty.error_kind == "empty"

    # ---- 6. 非流式 chat 通过假客户端 ----
    fake_client = FakeClient(result=raw_response)
    p._client = fake_client
    resp = await p.chat(messages=[{"role": "user", "content": "hi"}])
    assert resp.content == "答案"
    assert fake_client.chat.completions.kwargs["model"] == "deepseek-v4-flash"
    # 抛异常也要转成 LLMResponse（不抛给调用方）
    p._client = FakeClient(exc=ConnectionError("network down"))
    resp_err = await p.chat(messages=[])
    assert resp_err.finish_reason == "error" and resp_err.error_kind == "connection"
    assert "调用 LLM 出错" in (resp_err.content or "")

    # ---- 7. 流式解析：正文 / 思维链 / 工具调用分片拼接 / usage ----
    chunks = [
        {"choices": [{"delta": {"reasoning_content": "先想想"}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": "你"}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": "好"}, "finish_reason": None}]},
        {"choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": "call_1", "function": {"name": "calc", "arguments": '{"a": '}}
        ]}, "finish_reason": None}]},
        {"choices": [{"delta": {"tool_calls": [
            {"index": 0, "function": {"arguments": "1}"}}
        ]}, "finish_reason": "tool_calls"}]},
        {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5,
                                  "total_tokens": 15, "prompt_cache_hit_tokens": 3}},
    ]
    p._client = FakeClient(result=FakeStream(chunks))
    content_deltas: list[str] = []
    thinking_deltas: list[str] = []

    async def on_content(text: str) -> None:
        content_deltas.append(text)

    async def on_thinking(text: str) -> None:
        thinking_deltas.append(text)

    stream_resp = await p.chat_stream(
        messages=[{"role": "user", "content": "hi"}],
        on_content_delta=on_content, on_thinking_delta=on_thinking,
    )
    assert content_deltas == ["你", "好"]
    assert thinking_deltas == ["先想想"]
    assert stream_resp.content == "你好"
    assert stream_resp.reasoning_content == "先想想"
    assert stream_resp.finish_reason == "tool_calls"
    assert stream_resp.tool_calls[0].id == "call_1" and stream_resp.tool_calls[0].name == "calc"
    assert stream_resp.tool_calls[0].arguments == {"a": 1}
    assert stream_resp.usage.input_tokens == 10 and stream_resp.usage.output_tokens == 5
    assert stream_resp.usage.total_tokens == 15 and stream_resp.usage.cache_read_tokens == 3
    stream_kwargs = p._client.chat.completions.kwargs
    assert stream_kwargs["stream"] is True
    assert stream_kwargs["stream_options"] == {"include_usage": True}

    # ---- 8. 重试：暂时性错误重试、不可重试直接返回 ----
    retry_provider = ChatOnlyProvider([
        LLMResponse.error("429 rate limit", error_should_retry=True),
        LLMResponse(content="ok", finish_reason="stop"),
    ])
    ok = await retry_provider.chat_with_retry(messages=[])
    assert ok.content == "ok" and retry_provider.calls == 2

    stop_provider = ChatOnlyProvider([
        LLMResponse.error("insufficient_quota", error_should_retry=False),
    ])
    bad = await stop_provider.chat_with_retry(messages=[])
    assert bad.finish_reason == "error" and stop_provider.calls == 1

    assert LLMProvider._is_transient(LLMResponse(content="x", error_status_code=503)) is True
    assert LLMProvider._is_transient(LLMResponse(content="insufficient_quota", error_status_code=429)) is False
    assert LLMProvider._is_transient(LLMResponse(content="x")) is False

    # ---- 9. 默认 chat_stream 退化实现（调用 chat 并一次性回调）----
    fallback = ChatOnlyProvider([LLMResponse(content="完整回答", finish_reason="stop")])
    fallback_deltas: list[str] = []

    async def cb(text: str) -> None:
        fallback_deltas.append(text)

    fallback_resp = await fallback.chat_stream(messages=[], on_content_delta=cb)
    assert fallback_resp.content == "完整回答"
    assert fallback_deltas == ["完整回答"]

    print("[OK] LLM 接入层测试通过：注册表 / 工厂 / 参数 / 解析 / 流式 / 重试")


if __name__ == "__main__":
    asyncio.run(main())
