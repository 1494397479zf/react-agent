"""编排层测试：不花 API 验证 Node/Flow 的分支与串联逻辑。

运行：
    .venv/Scripts/python.exe tests/test_flow.py
"""
from __future__ import annotations

import asyncio

from react_agent.flow import Flow, Node
from react_agent.flow.node import NodeOutput


class UpperNode(Node):
    """把输入变大写，返回 action="next"。"""

    async def exec(self, payload) -> NodeOutput:
        return "next", str(payload).upper()


class ExclaimNode(Node):
    """给输入加感叹号，返回 action="default"。"""

    async def exec(self, payload) -> NodeOutput:
        return "default", str(payload) + "!"


class BranchNode(Node):
    """根据输入内容决定走哪条分支：包含 'a' 走 left，否则走 right。"""

    async def exec(self, payload) -> NodeOutput:
        if "a" in str(payload):
            return "left", payload
        return "right", payload


class FlakyNode(Node):
    """前两次执行失败，第三次成功——用来验证重试。"""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.attempts = 0

    async def exec(self, payload) -> NodeOutput:
        self.attempts += 1
        if self.attempts < 3:
            raise RuntimeError("临时故障")
        return "default", f"成功(第{self.attempts}次)"


async def main() -> None:
    # ---- 测试 1：串联两个节点 ----
    upper, exclaim = UpperNode(), ExclaimNode()
    upper - "next" >> exclaim
    _, result = await Flow(upper).run("hello")
    assert result == "HELLO!", f"串联结果错误: {result!r}"

    # ---- 测试 2：分支 ----
    branch, left, right = BranchNode(), UpperNode(), ExclaimNode()
    branch - "left" >> left
    branch - "right" >> right
    _, r1 = await Flow(branch).run("abc")   # 含 a → left → 大写
    _, r2 = await Flow(branch).run("xyz")   # 不含 a → right → 加感叹号
    assert r1 == "ABC", f"左分支错误: {r1!r}"
    assert r2 == "xyz!", f"右分支错误: {r2!r}"

    # ---- 测试 3：重试 ----
    flaky = FlakyNode(max_retries=5, wait=0)
    _, r3 = await Flow(flaky).run(None)
    assert r3 == "成功(第3次)", f"重试结果错误: {r3!r}"
    assert flaky.attempts == 3

    print("[OK] 编排层测试通过：串联 / 分支 / 重试 均正确")


if __name__ == "__main__":
    asyncio.run(main())
