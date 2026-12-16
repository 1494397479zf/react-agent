"""并行 workflow 演示：同时查询多个城市的天气，再由模型汇总。

流程结构：

    ParallelNode（split = 城市列表，子流程 = 查一个城市的天气）
        │  asyncio.gather 并行执行 3 个分支
        ▼
    join（拼成多行文本）──"summarize"──▶ LLMNode（一句话总结）

用法（项目根目录）：
    python examples/parallel_demo.py
"""
from __future__ import annotations

import asyncio
import sys
import time
from urllib.parse import quote

from react_agent.flow import Flow, LLMNode, Node, ParallelNode
from react_agent.flow.node import NodeOutput
from react_agent.llm.factory import get_provider
from react_agent.tools import bash

# 要并行查询的城市（wttr.in 用英文名更稳定）
CITIES = ["Beijing", "Shanghai", "Guangzhou"]


class FetchWeatherNode(Node):
    """查询单个城市的天气（子流程只有一个节点，自然无状态）。"""

    async def exec(self, payload) -> NodeOutput:
        city = str(payload)
        command = f'curl -s -m 20 "https://wttr.in/{quote(city)}?format=3"'
        params = bash.validate({"command": command})
        result = await bash.execute("weather", params)

        # 取第一行有效输出（去掉可能出现的退出码提示行）
        lines = [
            line for line in result.content.splitlines()
            if line.strip() and not line.startswith("[退出码")
        ]
        text = lines[0] if lines else result.content
        return "default", f"{city}: {text}"


async def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    provider = get_provider("deepseek")

    # 1. 子流程：查一个城市的天气
    subflow = Flow(FetchWeatherNode(name="fetch_weather"))

    # 2. 并行节点：split 把城市列表当分支输入；join 把结果拼成多行文本
    def join_weather(results: list) -> str:
        print("各城市结果（并行完成）：")
        for r in results:
            print("  -", r)
        return "\n".join(str(r) for r in results)

    parallel = ParallelNode(
        subflow,
        split=lambda cities: list(cities),
        join=join_weather,
        next_action="summarize",
        name="parallel_weather",
    )

    # 3. 汇总节点：把并行结果交给模型做一句话总结
    summarize = LLMNode(
        provider,
        system_prompt="你是一个简洁的助手，请用一句话总结这些城市的天气。",
        next_action="default",
        name="summarize",
    )

    # 4. 连线并运行
    parallel - "summarize" >> summarize
    start = time.perf_counter()
    action, result = await Flow(parallel).run(CITIES)
    elapsed = time.perf_counter() - start

    print(f"\n并行查询 {len(CITIES)} 个城市，总耗时 {elapsed:.2f}s")
    print(f"最终动作: {action}")
    print(f"最终结果: {result}")


if __name__ == "__main__":
    asyncio.run(main())
