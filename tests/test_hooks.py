"""Hook 预设测试（不花 API）：GoalHook / 守卫 / 次数上限 / 截断 / 统计 / 组合。

运行：
    .venv/Scripts/python.exe tests/test_hooks.py
"""
from __future__ import annotations

import asyncio

from pydantic import BaseModel

from react_agent.agent.agent import Agent
from react_agent.agent.hook_presets import (
    DangerousCommandGuard,
    GoalHook,
    StatsHook,
    ToolCallLimitHook,
    TruncateToolOutputHook,
    chain_after,
    chain_before,
    chain_finish_turn,
)
from react_agent.agent.hooks import BeforeToolCallContext
from react_agent.agent.messages import Message, Role
from react_agent.agent.tools import Tool, ToolResult
from react_agent.llm.base import LLMProvider
from react_agent.llm.types import LLMResponse, ToolCallRequest
from react_agent.tools import bash


class ScriptProvider(LLMProvider):
    """按脚本返回响应并记录每次请求。"""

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
    """记录调用并返回 "echo:<text>" 的工具。"""
    async def _echo(tool_call_id, params: EchoParams, on_update=None) -> ToolResult:
        log.append(params.text)
        return ToolResult(content=f"echo:{params.text}")

    return Tool(name="echo", description="回声", parameters=EchoParams, execute=_echo)


def tool_call(call_id: str, name: str, arguments: dict, finish_reason: str = "tool_calls") -> LLMResponse:
    return LLMResponse(
        content=None,
        tool_calls=[ToolCallRequest(id=call_id, name=name, arguments=arguments)],
        finish_reason=finish_reason,
    )


async def main() -> None:
    # ---- 1. GoalHook：模型调用 goal_complete 才结束 ----
    provider = ScriptProvider([
        LLMResponse(content="我先说说思路", finish_reason="stop"),   # 没完成 → 触发目标提醒
        tool_call("g1", "goal_complete", {"summary": "目标已完成"}),
    ])
    goal = GoalHook("输出最终总结")
    agent = Agent(
        provider, tools=goal.tools(), system_prompt="测试", max_steps=5,
        after_tool_call=goal.after_tool_call,
        finish_turn=goal.finish_turn,
    )
    await agent.prompt("开始")
    assert len(provider.calls) == 2, f"应在提醒后继续运行一轮，实际调用 {len(provider.calls)} 次"
    assert goal.completed and goal.completed_summary == "目标已完成"
    assert goal.reminders_sent == 1
    assert any("【目标提醒】" in (m.get("content") or "") for m in provider.calls[1]), (
        "第二轮请求应包含目标提醒消息"
    )

    # ---- 2. GoalHook：自定义 checker 判定完成 ----
    def checker(ctx) -> bool:
        return any(
            "完成" in (m.content or "")
            for m in ctx.messages if m.role == Role.ASSISTANT
        )

    provider = ScriptProvider([LLMResponse(content="任务已经完成", finish_reason="stop")])
    goal = GoalHook("完成某项任务", checker=checker)
    agent = Agent(
        provider, tools=goal.tools(), system_prompt="测试", max_steps=5,
        after_tool_call=goal.after_tool_call, finish_turn=goal.finish_turn,
    )
    await agent.prompt("开始")
    assert len(provider.calls) == 1
    assert goal.completed and goal.reminders_sent == 0

    # ---- 3. GoalHook：超过 max_reminders 后结束 ----
    provider = ScriptProvider([
        LLMResponse(content="答1", finish_reason="stop"),
        LLMResponse(content="答2", finish_reason="stop"),
    ])
    goal = GoalHook("完不成的目标", max_reminders=1)
    agent = Agent(
        provider, tools=goal.tools(), system_prompt="测试", max_steps=5,
        after_tool_call=goal.after_tool_call, finish_turn=goal.finish_turn,
    )
    await agent.prompt("开始")
    assert len(provider.calls) == 2
    assert goal.reminders_sent == 1 and not goal.completed

    # ---- 4. DangerousCommandGuard：拦截危险 bash 命令 ----
    guard = DangerousCommandGuard()
    blocked = await guard.before_tool_call(BeforeToolCallContext(
        message=Message.system("s"), tool_call_id="c1", tool_name="bash",
        args={"command": "rm -rf /tmp/xxx"}, messages=[],
    ))
    assert blocked is not None and blocked.block
    assert "危险命令被拦截" in blocked.reason
    safe = await guard.before_tool_call(BeforeToolCallContext(
        message=Message.system("s"), tool_call_id="c2", tool_name="bash",
        args={"command": "echo hello"}, messages=[],
    ))
    assert safe is None

    # 通过 Agent 走一遍：危险命令不执行，返回错误结果，循环继续到最终答案
    provider = ScriptProvider([
        tool_call("c1", "bash", {"command": "rm -rf /tmp/should_not_run_xxx"}),
        LLMResponse(content="好的", finish_reason="stop"),
    ])
    agent = Agent(
        provider, tools=[bash], system_prompt="测试", max_steps=5,
        before_tool_call=guard.before_tool_call,
    )
    messages = await agent.prompt("执行")
    tool_msgs = [m for m in messages if m.role == Role.TOOL]
    assert len(tool_msgs) == 1 and tool_msgs[0].is_error
    assert "危险命令被拦截" in tool_msgs[0].content
    assert agent.final_answer == "好的"

    # ---- 5. ToolCallLimitHook：超过次数上限的调用被拦截 ----
    log: list[str] = []
    provider = ScriptProvider([
        tool_call("c1", "echo", {"text": "1"}),
        tool_call("c2", "echo", {"text": "2"}),
        LLMResponse(content="结束", finish_reason="stop"),
    ])
    limit = ToolCallLimitHook(max_calls=1)
    agent = Agent(
        provider, tools=[make_echo_tool(log)], system_prompt="测试", max_steps=5,
        before_tool_call=limit.before_tool_call,
    )
    messages = await agent.prompt("执行")
    assert log == ["1"], f"第二次调用应被拦截: {log}"
    assert limit.call_count == 1
    tool_msgs = [m for m in messages if m.role == Role.TOOL]
    assert len(tool_msgs) == 2
    assert not tool_msgs[0].is_error and tool_msgs[1].is_error
    assert "上限" in tool_msgs[1].content

    # ---- 6. TruncateToolOutputHook + StatsHook + chain 组合 ----
    log = []
    provider = ScriptProvider([
        tool_call("c1", "echo", {"text": "hello world"}),
        LLMResponse(content="完成", finish_reason="stop"),
    ])
    truncate = TruncateToolOutputHook(max_chars=5)
    stats = StatsHook()
    agent = Agent(
        provider, tools=[make_echo_tool(log)], system_prompt="测试", max_steps=5,
        after_tool_call=chain_after(stats.after_tool_call, truncate.after_tool_call),
        finish_turn=chain_finish_turn(stats.finish_turn),
    )
    messages = await agent.prompt("x")
    tool_msgs = [m for m in messages if m.role == Role.TOOL]
    assert tool_msgs[0].content.startswith("echo:") and "已截断" in tool_msgs[0].content
    assert stats.tool_calls == 1 and stats.tool_errors == 0
    assert stats.turns == 2, f"应有 2 轮 finish_turn，实际 {stats.turns}"
    assert "工具调用=1" in stats.summary()

    # ---- 7. chain_before：任意一个 hook block 即生效 ----
    called: list[int] = []

    async def noop_before(ctx):
        called.append(1)
        return None

    chained = chain_before(noop_before, guard.before_tool_call)
    res = await chained(BeforeToolCallContext(
        message=Message.system("s"), tool_call_id="c", tool_name="bash",
        args={"command": "rm -rf /"}, messages=[],
    ))
    assert res is not None and res.block and called == [1]

    print("[OK] Hook 预设测试通过：GoalHook / 危险命令拦截 / 次数上限 / 输出截断 / 统计 / 组合")


if __name__ == "__main__":
    asyncio.run(main())
