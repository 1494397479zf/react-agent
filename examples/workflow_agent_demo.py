"""workflow 编排演示（进阶）：Agent 写文件 → 校验分支 → 模型总结。

展示编排层把三种能力串成一条流程：
1. AgentNode ：跑一次完整 ReAct 循环（读 purpose.md，写 notes/topic.txt）
2. CheckNode ：自定义节点，读回文件并按内容决定走哪条分支
3. LLMNode   ：把校验结果总结成一句话
（校验不通过时走 fallback 分支）

用法（项目根目录）：
    python examples/workflow_agent_demo.py
"""
from __future__ import annotations

import asyncio
import os
import sys

from dotenv import load_dotenv

from react_agent.agent.agent import Agent
from react_agent.flow import AgentNode, Flow, LLMNode, Node
from react_agent.flow.node import NodeOutput
from react_agent.llm.factory import get_provider
from react_agent.tools import read, write

TARGET_FILE = "notes/topic.txt"

AGENT_PROMPT = (
    "你会使用 read 和 write 工具。请读取 purpose.md，"
    "提取其中的课题名称，写入 notes/topic.txt（只写课题名称本身，不要加其他内容）。"
)

SUMMARIZE_PROMPT = "你是一个简洁的助手，请用一句话总结用户给的内容。"


class CheckNode(Node):
    """校验节点：读回 TARGET_FILE，包含 ReAct 走 ok 分支，否则走 missing。"""

    async def exec(self, payload) -> NodeOutput:
        params = read.validate({"path": TARGET_FILE})
        result = await read.execute("check-read", params)
        content = result.content if not result.is_error else "文件不存在"
        if not result.is_error and "ReAct" in content:
            return "ok", content.strip()
        return "missing", content


class FallbackNode(Node):
    """校验未通过时走这里，直接把情况返回。"""

    async def exec(self, payload) -> NodeOutput:
        return "default", f"校验未通过：{payload}"


async def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    load_dotenv()
    if not os.environ.get("DEEPSEEK_API_KEY"):
        print("⚠️  请先设置 DEEPSEEK_API_KEY")
        sys.exit(1)

    provider = get_provider("deepseek")

    # 1. 创建节点
    agent = Agent(provider, tools=[read, write], system_prompt=AGENT_PROMPT)
    agent_node = AgentNode(agent, name="agent", next_action="check")
    check_node = CheckNode(name="check")
    summarize_node = LLMNode(
        provider, system_prompt=SUMMARIZE_PROMPT, next_action="default", name="summarize",
    )
    fallback_node = FallbackNode(name="fallback")

    # 2. 连线：agent → check；check 按结果分支到 summarize / fallback
    agent_node - "check" >> check_node
    check_node - "ok" >> summarize_node
    check_node - "missing" >> fallback_node

    # 3. 运行
    flow = Flow(agent_node)
    action, result = await flow.run(
        f"读取 purpose.md，把课题名称写入 {TARGET_FILE}"
    )
    print(f"流程最终动作: {action}")
    print(f"流程结果: {result}")


if __name__ == "__main__":
    asyncio.run(main())
