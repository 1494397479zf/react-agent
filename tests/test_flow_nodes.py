"""编排层内置节点测试：不花 API 验证 LLMNode / ToolNode / AgentNode。

运行：
    .venv/Scripts/python.exe tests/test_flow_nodes.py
"""
from __future__ import annotations

import asyncio

from pydantic import BaseModel

from react_agent.agent.agent import Agent
from react_agent.agent.tools import Tool, ToolResult
from react_agent.flow import AgentNode, Flow, LLMNode, ToolNode
from react_agent.llm.base import LLMProvider
from react_agent.llm.types import LLMResponse, ToolCallRequest


class StubProvider(LLMProvider):
    """按脚本返回预设响应的假 provider。"""

    def __init__(self, script: list[LLMResponse]) -> None:
        super().__init__(provider_name="stub")
        self.script = list(script)
        self.calls = 0

    def get_default_model(self) -> str:
        return "stub-model"

    async def chat(self, messages, **kwargs) -> LLMResponse:
        self.calls += 1
        return self.script.pop(0)


class AddParams(BaseModel):
    a: int
    b: int


async def _add(tool_call_id, params: AddParams, on_update=None) -> ToolResult:
    return ToolResult(content=str(params.a + params.b))


add_tool = Tool(name="add", description="两数相加", parameters=AddParams, execute=_add)


async def main() -> None:
    # ---- 1. LLMNode：调用模型并把回答作为 payload 传给下一个 ----
    p1 = StubProvider([LLMResponse(content="模型回答", finish_reason="stop")])
    llm_node = LLMNode(p1, system_prompt="你是测试助手", name="llm")
    action, output = await Flow(llm_node).run("你好")
    assert action == "default", f"默认动作应为 default，实际 {action!r}"
    assert output == "模型回答", f"LLMNode 输出错误: {output!r}"
    assert p1.calls == 1

    # ---- 2. ToolNode：payload 作为工具参数，返回工具结果文本 ----
    tool_node = ToolNode(add_tool, name="tool")
    action, output = await Flow(tool_node).run({"a": 1, "b": 2})
    assert output == "3", f"ToolNode 输出错误: {output!r}"

    # ---- 3. AgentNode：payload 作为任务，返回 Agent 最终答案 ----
    script = [
        LLMResponse(
            content=None,
            tool_calls=[ToolCallRequest(id="c1", name="add", arguments={"a": 20, "b": 22})],
            finish_reason="tool_calls",
        ),
        LLMResponse(content="答案是 42", finish_reason="stop"),
    ]
    p2 = StubProvider(script)
    agent = Agent(p2, tools=[add_tool], system_prompt="测试")
    agent_node = AgentNode(agent, name="agent")
    action, output = await Flow(agent_node).run("20 加 22 等于多少")
    assert output == "答案是 42", f"AgentNode 输出错误: {output!r}"
    assert p2.calls == 2, f"期望 2 次模型调用，实际 {p2.calls}"

    print("[OK] 节点测试通过：LLMNode / ToolNode / AgentNode")


if __name__ == "__main__":
    main_result = asyncio.run(main())
