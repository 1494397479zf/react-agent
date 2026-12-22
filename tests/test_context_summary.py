"""上下文摘要压缩测试：不花 API 验证摘要生成、替换旧消息、合并旧摘要、失败回退。

运行：
    .venv/Scripts/python.exe tests/test_context_summary.py
"""
from __future__ import annotations

import asyncio

from react_agent.agent.agent import Agent
from react_agent.agent.context import (
    SUMMARY_PREFIX,
    is_summary_message,
    summarize_messages,
)
from react_agent.agent.events import ContextTrimmed
from react_agent.agent.messages import Message, Role
from react_agent.llm.base import LLMProvider
from react_agent.llm.types import LLMResponse, ToolCallRequest


class SummaryProvider(LLMProvider):
    """区分两类调用：chat（摘要请求）与 chat_stream（主循环请求）。"""

    def __init__(self, summary_replies: list) -> None:
        super().__init__(provider_name="fake")
        self.summary_replies = list(summary_replies)
        self.chat_requests: list[list] = []     # 摘要请求
        self.stream_requests: list[list] = []   # 主请求

    def get_default_model(self) -> str:
        return "fake-model"

    async def chat(self, messages, **kwargs) -> LLMResponse:
        self.chat_requests.append(messages)
        reply = self.summary_replies.pop(0)
        if isinstance(reply, LLMResponse):
            return reply
        return LLMResponse(content=reply, finish_reason="stop")

    async def chat_stream(self, messages, tools=None, model=None, max_tokens=4096,
                          temperature=0.7, reasoning_effort=None, tool_choice=None,
                          on_content_delta=None, on_thinking_delta=None,
                          on_tool_call_delta=None) -> LLMResponse:
        self.stream_requests.append(messages)
        return LLMResponse(content="主回答", finish_reason="stop")


def big_history() -> list[Message]:
    """一段很长的历史：1 条 system + 6 条各约 200 token 的用户消息。"""
    return [Message.system("测试助手")] + [
        Message.user(f"旧消息{i}: " + "内容" * 100) for i in range(6)
    ]


async def main() -> None:
    # ---- 0. summarize_messages 基本行为：把工具调用/结果也带进摘要请求 ----
    p0 = SummaryProvider(["工具调用摘要"])
    out = await summarize_messages(p0, [
        Message(role=Role.ASSISTANT, tool_calls=[
            ToolCallRequest(id="c1", name="read", arguments={"path": "a.txt"})]),
        Message.tool("a.txt 的内容", "c1", "read"),
    ])
    assert out == "工具调用摘要"
    sent_text = p0.chat_requests[0][1]["content"]
    assert "read" in sent_text and "a.txt 的内容" in sent_text

    # ---- 1. 超预算触发摘要压缩：旧消息被摘要消息替换 ----
    provider = SummaryProvider(["已压缩的摘要"])
    agent = Agent(
        provider, system_prompt="测试助手",
        max_context_tokens=500, reserve_tokens=50, keep_recent=2,
    )
    agent.messages = big_history()

    events: list = []
    agent.subscribe(events.append)
    await agent.prompt("新问题")

    # 调用了 1 次摘要
    assert len(provider.chat_requests) == 1, "应调用一次模型生成摘要"
    summary_prompt = provider.chat_requests[0][1]["content"]
    assert "旧消息0" in summary_prompt, "摘要请求应包含被压缩的旧消息"

    # 主请求里：system + 摘要消息 + 最近消息（旧消息已被摘要替换）
    sent = provider.stream_requests[0]
    contents = [m.get("content") or "" for m in sent]
    assert sent[0]["role"] == "system" and sent[-1]["content"] == "新问题"
    assert contents[1].startswith(SUMMARY_PREFIX), f"第二条应是摘要消息: {contents[:3]}"
    assert "已压缩的摘要" in contents[1]
    assert all("旧消息0" not in c for c in contents), "最旧的消息应被压缩掉"
    assert len(sent) < 8, "发给模型的消息数应减少"

    # 历史已被就地替换为「摘要 + 最近」，不是只改副本
    assert sum(1 for m in agent.messages if is_summary_message(m)) == 1
    assert all("旧消息0" not in (m.content or "") for m in agent.messages)
    assert agent.final_answer == "主回答"

    trimmed_events = [e for e in events if isinstance(e, ContextTrimmed)]
    assert len(trimmed_events) == 1 and trimmed_events[0].removed_messages > 0

    # ---- 2. 已有摘要时，在旧摘要基础上合并更新（不会出现两条摘要）----
    provider2 = SummaryProvider(["新的要点摘要"])
    agent2 = Agent(
        provider2, system_prompt="测试助手",
        max_context_tokens=500, reserve_tokens=50, keep_recent=2,
    )
    agent2.messages = big_history()
    agent2.messages.insert(1, Message.user(SUMMARY_PREFIX + "旧的要点"))
    await agent2.prompt("新问题")

    prompt2 = provider2.chat_requests[0][1]["content"]
    assert "已有摘要" in prompt2 and "旧的要点" in prompt2, "应把旧摘要带给模型合并更新"
    summary_msgs = [m for m in agent2.messages if is_summary_message(m)]
    assert len(summary_msgs) == 1, f"应只有一条摘要消息，实际 {len(summary_msgs)}"
    assert "新的要点摘要" in (summary_msgs[0].content or "")

    # ---- 3. 摘要失败时退回纯裁剪，不影响主流程 ----
    provider3 = SummaryProvider([
        LLMResponse(content="摘要模型报错", finish_reason="error", error_should_retry=False),
    ])
    agent3 = Agent(
        provider3, system_prompt="测试助手",
        max_context_tokens=500, reserve_tokens=50, keep_recent=2,
    )
    agent3.messages = big_history()
    await agent3.prompt("新问题")

    sent3 = provider3.stream_requests[0]
    assert len(sent3) < 8, "摘要失败时应退回纯裁剪，请求消息数仍减少"
    assert not any((m.get("content") or "").startswith(SUMMARY_PREFIX) for m in sent3)
    # 退回纯裁剪不破坏原始历史
    assert any("旧消息0" in (m.content or "") for m in agent3.messages)
    assert agent3.final_answer == "主回答"

    # ---- 4. summarize_context=False：关闭摘要，只做纯裁剪 ----
    provider4 = SummaryProvider([])
    agent4 = Agent(
        provider4, system_prompt="测试助手",
        max_context_tokens=500, reserve_tokens=50, keep_recent=2,
        summarize_context=False,
    )
    agent4.messages = big_history()
    await agent4.prompt("新问题")
    assert provider4.chat_requests == [], "关闭摘要时不应调用摘要模型"
    assert len(provider4.stream_requests[0]) < 8

    print("[OK] 摘要压缩测试通过：生成摘要 / 替换旧消息 / 合并旧摘要 / 失败回退 / 可关闭")


if __name__ == "__main__":
    asyncio.run(main())
