"""上下文管理测试：token 估算、裁剪规则、工具调用成组、与循环集成。

运行：
    .venv/Scripts/python.exe tests/test_context.py
"""
from __future__ import annotations

import asyncio

from react_agent.agent.agent import Agent
from react_agent.agent.context import (
    estimate_context_tokens,
    estimate_message_tokens,
    estimate_messages_tokens,
    trim_messages,
)
from react_agent.agent.events import ContextTrimmed
from react_agent.agent.messages import Message, Role
from react_agent.llm.base import LLMProvider
from react_agent.llm.types import LLMResponse, ToolCallRequest, Usage


class RecordingProvider(LLMProvider):
    """记录每次请求实际收到的 messages，用于验证裁剪结果。"""

    def __init__(self) -> None:
        super().__init__(provider_name="fake")
        self.received: list[list[dict]] = []

    def get_default_model(self) -> str:
        return "fake-model"

    async def chat(self, messages, **kwargs) -> LLMResponse:
        return LLMResponse(content="ok", finish_reason="stop")

    async def chat_stream(self, messages, tools=None, model=None, max_tokens=4096,
                          temperature=0.7, reasoning_effort=None, tool_choice=None,
                          on_content_delta=None, on_thinking_delta=None,
                          on_tool_call_delta=None) -> LLMResponse:
        self.received.append(messages)
        return LLMResponse(content="ok", finish_reason="stop")


def check_tool_pairs(messages: list[Message]) -> None:
    """检查工具调用和工具结果没有被拆散（没有孤儿 tool / 孤儿 tool_call）。"""
    pending: set[str] = set()
    for m in messages:
        if m.role == Role.ASSISTANT and m.tool_calls:
            assert not pending, f"上一个工具调用缺少结果: {pending}"
            pending = {tc.id for tc in m.tool_calls}
        elif m.role == Role.TOOL:
            assert m.tool_call_id in pending, f"孤儿 tool 结果: {m.tool_call_id}"
            pending.discard(m.tool_call_id)
        else:
            assert not pending, f"工具调用缺少结果: {pending}"
    assert not pending, f"工具调用缺少结果: {pending}"


async def main() -> None:
    # ---- 1. 单条消息的 token 估算 ----
    assert estimate_message_tokens(Message.user("hello world")) == 4 + 3   # 4 固定 + ceil(11/4)
    assert estimate_message_tokens(Message.user("你好世界")) == 4 + 4       # 中文 1 字 1 token
    tc_msg = Message(
        role=Role.ASSISTANT,
        tool_calls=[ToolCallRequest(id="1", name="read", arguments={"path": "a.txt"})],
    )
    assert estimate_message_tokens(tc_msg) >= 10, "工具调用的名字和参数应计入 token"

    # ---- 2. estimate_context_tokens：优先用上次 usage + 尾部估算 ----
    assistant_with_usage = Message(
        role=Role.ASSISTANT, content="hi", stop_reason="stop",
        usage=Usage(input_tokens=100, output_tokens=20, total_tokens=120),
    )
    trailing = Message.user("新增的中文内容")
    msgs = [Message.system("系统"), Message.user("问题"), assistant_with_usage, trailing]
    expected = 120 + estimate_message_tokens(trailing)
    assert estimate_context_tokens(msgs) == expected, (
        f"应使用 usage 120 + 尾部估算，实际 {estimate_context_tokens(msgs)} != {expected}"
    )
    # 没有 usage 时退化为纯字符估算
    plain = [Message.user("你好"), Message.user("hi")]
    assert estimate_context_tokens(plain) == estimate_messages_tokens(plain)

    # ---- 3. trim_messages：超预算裁最旧、保留 system 和最近消息 ----
    big = [Message.system("系统提示")]
    for i in range(8):
        big.append(Message.user(f"第{i}条 " + "内容" * 100))   # 每条约 200 token
        big.append(Message(role=Role.ASSISTANT, content="回答" * 50))
    budget = 400
    trimmed = trim_messages(big, budget, keep_recent=2)
    assert trimmed[0] is big[0], "system 消息必须保留在最前"
    assert len(trimmed) < len(big), "超预算时应裁剪掉消息"
    assert estimate_messages_tokens(trimmed) <= budget or len(trimmed) == 3, (
        f"裁剪后估算 {estimate_messages_tokens(trimmed)} 应 <= {budget}"
    )
    assert trimmed[-1] is big[-1], "最后一条消息应保留"
    # 不超预算时原样返回
    assert len(trim_messages(big, 10_000_000)) == len(big)
    assert trim_messages([], 100) == []

    # ---- 4. 工具调用成组不拆散 ----
    tool_flow = [
        Message.system("系统"),
        Message.user("旧问题 " + "字" * 300),
        Message(role=Role.ASSISTANT, tool_calls=[
            ToolCallRequest(id="c1", name="read", arguments={"path": "a"}),
            ToolCallRequest(id="c2", name="read", arguments={"path": "b"}),
        ]),
        Message.tool("结果一 " + "字" * 200, "c1", "read"),
        Message.tool("结果二 " + "字" * 200, "c2", "read"),
        Message(role=Role.ASSISTANT, content="最终答案"),
        Message.user("新问题"),
    ]
    check_tool_pairs(tool_flow)   # 原始数据本身应满足配对
    # 预算很小，迫使裁剪掉前面部分；无论怎么裁，工具调用不能只剩一半
    for small_budget in (50, 300, 600):
        out = trim_messages(tool_flow, small_budget, keep_recent=2)
        check_tool_pairs(out)

    # ---- 5. 与 Agent 循环集成（FakeProvider，不花 API）----
    provider = RecordingProvider()
    agent = Agent(
        provider,
        system_prompt="你是测试助手",
        max_context_tokens=300,
        reserve_tokens=50,      # 预算 = 300 - 50 = 250
        keep_recent=2,
    )
    # 造一段很长的历史（估算远超预算），最后再问一个新问题
    agent.messages = [Message.system("你是测试助手")]
    for i in range(6):
        agent.messages.append(Message.user(f"旧消息{i}: " + "很长的内容" * 80))
    history_len_before = len(agent.messages)

    events: list = []
    agent.subscribe(events.append)
    await agent.prompt("新问题")

    sent = provider.received[0]
    assert sent[0]["role"] == "system", "发给模型的第一条必须是 system"
    assert sent[-1]["content"] == "新问题", "最后一条应是新的用户问题"
    assert len(sent) < history_len_before + 1, "发给模型的消息应少于完整历史（说明裁剪生效）"

    trimmed_events = [e for e in events if isinstance(e, ContextTrimmed)]
    assert len(trimmed_events) == 1, f"应发出一次 ContextTrimmed 事件: {events}"
    assert trimmed_events[0].removed_messages > 0
    assert trimmed_events[0].messages_after == len(sent)

    # 原始历史没有被破坏（裁剪只作用于发给模型的副本）
    assert len(agent.messages) > len(sent), "agent.messages 应仍保留完整历史"
    assert agent.final_answer == "ok"

    print("[OK] 上下文管理测试通过：估算 / 裁剪 / 工具成组 / 循环集成")


if __name__ == "__main__":
    asyncio.run(main())
