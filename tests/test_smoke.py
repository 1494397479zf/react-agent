"""不花 API 的冒烟测试：用假 Provider 验证整个 ReAct 循环能跑通。

原理：FakeProvider 按脚本返回预设的 LLMResponse（第一轮给一个工具调用，
第二轮给最终答案），从而在完全不联网、不花 token 的情况下，验证
「模型要调工具 → 循环执行工具 → 回填结果 → 模型给出最终答案」这条链路。

运行：
    .venv/Scripts/python.exe tests/test_smoke.py
"""
from __future__ import annotations

import asyncio

from pydantic import BaseModel

from react_agent.agent.agent import Agent
from react_agent.agent.tools import Tool, ToolResult
from react_agent.llm.base import LLMProvider
from react_agent.llm.types import LLMResponse, ToolCallRequest


class DoubleParams(BaseModel):
    """测试用工具参数：一个整数。"""

    value: int


async def _double(tool_call_id, params: DoubleParams, on_update=None) -> ToolResult:
    """测试用工具：把数字翻倍。"""
    return ToolResult(content=str(params.value * 2), structured_content=params.value * 2)


# 一个不依赖文件系统、结果确定的测试工具
double_tool = Tool(name="double", description="把输入数字翻倍", parameters=DoubleParams, execute=_double)


class FakeProvider(LLMProvider):
    """按脚本返回预设响应的假 provider。"""

    def __init__(self, script: list[LLMResponse]) -> None:
        super().__init__(provider_name="fake")
        self.script = list(script)   # 每次调用弹出一个预设响应
        self.call_count = 0

    def get_default_model(self) -> str:
        return "fake-model"

    async def chat(
        self, messages, tools=None, model=None, max_tokens=4096,
        temperature=0.7, reasoning_effort=None, tool_choice=None,
    ) -> LLMResponse:
        """非流式（本测试不会走到这里，但抽象方法必须实现）。"""
        self.call_count += 1
        return self.script.pop(0)

    async def chat_stream(
        self, messages, tools=None, model=None, max_tokens=4096,
        temperature=0.7, reasoning_effort=None, tool_choice=None,
        on_content_delta=None, on_thinking_delta=None, on_tool_call_delta=None,
    ) -> LLMResponse:
        """模拟流式：把预设内容逐字回调，再返回完整响应。"""
        self.call_count += 1
        resp = self.script.pop(0)
        if on_content_delta and resp.content:
            for ch in resp.content:
                await on_content_delta(ch)
        return resp


async def main() -> None:
    # 脚本：第一轮 → 要求调用 double；第二轮 → 最终答案
    script = [
        LLMResponse(
            content=None,
            tool_calls=[ToolCallRequest(id="call_1", name="double", arguments={"value": 21})],
            finish_reason="tool_calls",
        ),
        LLMResponse(content="结果是 42。", finish_reason="stop"),
    ]

    provider = FakeProvider(script)
    agent = Agent(provider, tools=[double_tool], system_prompt="测试")

    events = []
    agent.subscribe(events.append)

    messages = await agent.prompt("帮我算 21 的两倍")

    # ---- 断言 1：模型被调用了 2 次 ----
    assert provider.call_count == 2, f"期望 2 次调用，实际 {provider.call_count}"

    # ---- 断言 2：工具结果被正确回填 ----
    tool_msgs = [m for m in messages if m.role.value == "tool"]
    assert len(tool_msgs) == 1, f"期望 1 条工具消息，实际 {len(tool_msgs)}"
    assert tool_msgs[0].content == "42", f"工具结果应为 '42'，实际 {tool_msgs[0].content!r}"

    # ---- 断言 3：最终答案正确 ----
    assert agent.final_answer == "结果是 42。", f"最终答案错误: {agent.final_answer!r}"

    # ---- 断言 4：事件流包含工具执行事件 ----
    event_types = [type(e).__name__ for e in events]
    assert "ToolExecutionStart" in event_types and "ToolExecutionEnd" in event_types, event_types

    print("[OK] 冒烟测试通过：循环正确完成「工具调用 → 回填 → 最终答案」")
    print("   模型调用次数:", provider.call_count)
    print("   事件流:", " -> ".join(event_types))


if __name__ == "__main__":
    asyncio.run(main())
