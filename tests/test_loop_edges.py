"""ReAct 循环边界情况测试（不花 API）：
- max_steps 步数上限
- 模型报错时硬退出
- finish_reason=length 截断时工具不执行、判失败
- 工具不存在 / 参数校验失败
- before_tool_call 拦截
- finish_turn 返回 end 提前结束

运行：
    .venv/Scripts/python.exe tests/test_loop_edges.py
"""
from __future__ import annotations

import asyncio

from pydantic import BaseModel

from react_agent.agent.agent import Agent
from react_agent.agent.hooks import BeforeToolCallResult
from react_agent.agent.messages import Role
from react_agent.agent.tools import Tool, ToolResult
from react_agent.llm.base import LLMProvider
from react_agent.llm.types import LLMResponse, ToolCallRequest


class ScriptProvider(LLMProvider):
    """按脚本返回响应，并记录每次调用的 messages。"""

    def __init__(self, script: list[LLMResponse]) -> None:
        super().__init__(provider_name="fake")
        self.script = list(script)
        self.calls: list[list[dict]] = []

    def get_default_model(self) -> str:
        return "fake-model"

    async def chat(self, messages, **kwargs) -> LLMResponse:
        return await self._next(messages)

    async def chat_stream(self, messages, tools=None, model=None, max_tokens=4096,
                          temperature=0.7, reasoning_effort=None, tool_choice=None,
                          on_content_delta=None, on_thinking_delta=None,
                          on_tool_call_delta=None) -> LLMResponse:
        return await self._next(messages)

    async def _next(self, messages) -> LLMResponse:
        self.calls.append(messages)
        return self.script.pop(0)


class EchoParams(BaseModel):
    text: str


def make_echo_tool(log: list[str]) -> Tool:
    """一个记录调用次数的 echo 工具。"""
    async def _echo(tool_call_id, params: EchoParams, on_update=None) -> ToolResult:
        log.append(params.text)
        return ToolResult(content=f"echo:{params.text}")

    return Tool(name="echo", description="回声", parameters=EchoParams, execute=_echo)


def tool_call(call_id: str, name: str = "echo", arguments: dict | None = None,
              finish_reason: str = "tool_calls") -> LLMResponse:
    return LLMResponse(
        content=None,
        tool_calls=[ToolCallRequest(id=call_id, name=name,
                                    arguments=arguments if arguments is not None else {"text": call_id})],
        finish_reason=finish_reason,
    )


async def main() -> None:
    # ---- 1. max_steps 步数上限 ----
    log: list[str] = []
    script = [tool_call(f"c{i}") for i in range(5)]
    provider = ScriptProvider(script)
    agent = Agent(provider, tools=[make_echo_tool(log)], system_prompt="测试", max_steps=2)
    await agent.prompt("开始")
    assert len(provider.calls) == 2, f"max_steps=2 应只调用模型 2 次，实际 {len(provider.calls)}"
    assert log == ["c0", "c1"], f"应执行前两个工具调用: {log}"

    # ---- 2. 模型报错时硬退出（不重试、不再调用）----
    provider = ScriptProvider([LLMResponse.error("boom", error_should_retry=False)])
    agent = Agent(provider, tools=[make_echo_tool([])], system_prompt="测试", max_steps=5)
    await agent.prompt("你好")
    assert len(provider.calls) == 1
    assert agent.messages[-1].stop_reason == "error", "最后一条 assistant 应为 error"

    # ---- 3. finish_reason=length：响应被截断，工具不执行、判失败 ----
    log = []
    provider = ScriptProvider([
        tool_call("c1", arguments={"text": "不该执行"}, finish_reason="length"),
        LLMResponse(content="重新回答", finish_reason="stop"),
    ])
    agent = Agent(provider, tools=[make_echo_tool(log)], system_prompt="测试", max_steps=5)
    messages = await agent.prompt("你好")
    assert log == [], "截断时不应执行工具"
    tool_msgs = [m for m in messages if m.role == Role.TOOL]
    assert len(tool_msgs) == 1 and tool_msgs[0].is_error
    assert "截断" in tool_msgs[0].content
    assert agent.final_answer == "重新回答"
    assert len(provider.calls) == 2, "判失败后应继续请求模型"

    # ---- 4. 工具不存在 → 返回错误结果，循环继续 ----
    provider = ScriptProvider([
        tool_call("c1", name="no_such_tool", arguments={}),
        LLMResponse(content="好了", finish_reason="stop"),
    ])
    agent = Agent(provider, tools=[make_echo_tool([])], system_prompt="测试", max_steps=5)
    messages = await agent.prompt("x")
    tool_msgs = [m for m in messages if m.role == Role.TOOL]
    assert len(tool_msgs) == 1 and tool_msgs[0].is_error
    assert "不存在" in tool_msgs[0].content
    assert agent.final_answer == "好了"

    # ---- 5. 参数校验失败 → 返回错误结果，不执行工具 ----
    log = []
    provider = ScriptProvider([
        tool_call("c1", arguments={}),   # 缺少必填的 text
        LLMResponse(content="修正后回答", finish_reason="stop"),
    ])
    agent = Agent(provider, tools=[make_echo_tool(log)], system_prompt="测试", max_steps=5)
    messages = await agent.prompt("x")
    assert log == [], "参数校验失败时不应执行工具"
    tool_msgs = [m for m in messages if m.role == Role.TOOL]
    assert len(tool_msgs) == 1 and tool_msgs[0].is_error
    assert "参数校验失败" in tool_msgs[0].content
    assert agent.final_answer == "修正后回答"

    # ---- 6. before_tool_call 拦截 ----
    log = []

    async def block_before(ctx) -> BeforeToolCallResult:
        return BeforeToolCallResult(block=True, reason="禁止调用 echo")

    provider = ScriptProvider([
        tool_call("c1"),
        LLMResponse(content="被拦了", finish_reason="stop"),
    ])
    agent = Agent(
        provider, tools=[make_echo_tool(log)], system_prompt="测试", max_steps=5,
        before_tool_call=block_before,
    )
    messages = await agent.prompt("x")
    assert log == [], "被 before_tool_call 拦截时不应执行工具"
    tool_msgs = [m for m in messages if m.role == Role.TOOL]
    assert len(tool_msgs) == 1 and tool_msgs[0].is_error
    assert "禁止调用 echo" in tool_msgs[0].content
    assert agent.final_answer == "被拦了"

    # ---- 7. finish_turn 返回 end：本轮工具结果回填后提前结束 ----
    log = []

    async def end_turn(ctx) -> str:
        return "end"

    provider = ScriptProvider([tool_call("c1")])   # 只有一轮脚本，若多调一次会 IndexError
    agent = Agent(
        provider, tools=[make_echo_tool(log)], system_prompt="测试", max_steps=5,
        finish_turn=end_turn,
    )
    await agent.prompt("x")
    assert len(provider.calls) == 1, "finish_turn 返回 end 后不应再调用模型"
    assert log == ["c1"], "本轮工具应正常执行"

    print("[OK] 循环边界测试通过：max_steps / 报错退出 / 截断 / 未知工具 / 校验失败 / 拦截 / finish_turn")


if __name__ == "__main__":
    asyncio.run(main())
