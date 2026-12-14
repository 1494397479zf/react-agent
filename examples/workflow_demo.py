"""workflow 编排演示：读取文件 → 总结 的两步流程。

演示「把多个节点串成 workflow」，其中：
- ReadNode      调 read 工具读取文件
- SummarizeNode 调 LLM 做总结

用法（项目根目录）：
    python examples/workflow_demo.py
"""
from __future__ import annotations

import asyncio
import sys

from react_agent.flow import Flow, Node
from react_agent.flow.node import NodeOutput
from react_agent.llm.factory import get_provider
from react_agent.tools import read

SYSTEM_PROMPT = "你是一个简洁的助手，请用一句话总结用户给的内容。"


class ReadNode(Node):
    """读取节点：读一个文件，把内容传给下一步。"""

    async def exec(self, payload) -> NodeOutput:
        params = read.validate({"path": str(payload)})
        result = await read.execute("flow-read", params)
        if result.is_error:
            raise RuntimeError(result.content)
        # 返回 action="summarize"，下一步走 action 为 summarize 的边
        return "summarize", result.content


class SummarizeNode(Node):
    """总结节点：把上一步的搜索结果交给模型，输出一句话总结。"""

    def __init__(self, provider, **kwargs) -> None:
        super().__init__(**kwargs)
        self.provider = provider

    async def exec(self, payload) -> NodeOutput:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"请总结以下内容：{payload}"},
        ]
        resp = await self.provider.chat_with_retry(messages=messages)
        # action="default" 且没有后继节点 → 流程结束
        return "default", resp.content or ""


async def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    provider = get_provider("deepseek")

    # 1. 创建节点
    read_node = ReadNode(name="read")
    summarize_node = SummarizeNode(provider, name="summarize")

    # 2. 连线（链式语法）：read_node 返回 "summarize" 时 → 跳到 summarize
    read_node - "summarize" >> summarize_node

    # 3. 运行（payload 是传给第一个节点的文件路径）
    flow = Flow(read_node)
    _, result = await flow.run("purpose.md")

    print("Workflow 结果：", result)


if __name__ == "__main__":
    asyncio.run(main())
