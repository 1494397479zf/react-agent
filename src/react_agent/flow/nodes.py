"""可复用的内置节点：把「调模型」「调工具」「跑一次 Agent 循环」包装成 Node。

这样编排层就能像搭积木一样，把这些能力串成 workflow。
"""
from __future__ import annotations

from typing import Any

from ..agent.agent import Agent
from ..agent.messages import Message
from ..agent.tools import Tool
from ..llm.base import LLMProvider
from .node import Node, NodeOutput


class LLMNode(Node):
    """一次模型调用节点。

    payload 是用户输入文本；节点把它发给模型，返回 (next_action, 模型回答)。
    """

    def __init__(
        self,
        provider: LLMProvider,
        *,
        system_prompt: str | None = None,
        next_action: str = "default",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.provider = provider
        self.system_prompt = system_prompt
        self.next_action = next_action

    async def exec(self, payload: Any) -> NodeOutput:
        messages: list[dict[str, Any]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append(Message.user(str(payload)).to_llm_message())

        resp = await self.provider.chat_with_retry(messages=messages)
        return self.next_action, resp.content or ""


class ToolNode(Node):
    """调用单个工具的节点。

    注意：tool 执行需要「校验后的参数」，而编排层传下来的是任意 payload，
    所以这里约定 payload 是 **参数字典**，节点负责校验后调用工具。
    """

    def __init__(self, tool: Tool, *, next_action: str = "default", **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.tool = tool
        self.next_action = next_action

    async def exec(self, payload: Any) -> NodeOutput:
        params = self.tool.validate(payload)
        result = await self.tool.execute(self.tool.name, params)
        if result.is_error:
            # 工具出错就抛异常，交给 Node 的重试机制处理
            raise RuntimeError(result.content)
        return self.next_action, result.content


class AgentNode(Node):
    """跑一次完整 ReAct 循环的节点。

    payload 是用户任务文本；返回 (next_action, Agent 的最终答案)。
    这是「workflow 里嵌入一个自主决策的 Agent」的桥。
    """

    def __init__(self, agent: Agent, *, next_action: str = "default", **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.agent = agent
        self.next_action = next_action

    async def exec(self, payload: Any) -> NodeOutput:
        await self.agent.prompt(str(payload))
        return self.next_action, self.agent.final_answer or ""
