"""并行节点测试：不花 API 验证并行执行、结果汇总、容错与 fail_fast。

运行：
    .venv/Scripts/python.exe tests/test_parallel.py
"""
from __future__ import annotations

import asyncio
import time

from react_agent.flow import Flow, Node, ParallelNode
from react_agent.flow.node import NodeOutput


class SleepNode(Node):
    """睡一会儿再返回，用耗时证明分支确实是并行跑的。"""

    def __init__(self, delay: float = 0.2, **kwargs) -> None:
        super().__init__(**kwargs)
        self.delay = delay

    async def exec(self, payload) -> NodeOutput:
        await asyncio.sleep(self.delay)
        return "default", f"done:{payload}"


class MaybeFailNode(Node):
    """输入为 "bad" 时抛异常，否则正常返回。"""

    async def exec(self, payload) -> NodeOutput:
        if payload == "bad":
            raise RuntimeError("分支执行失败")
        return "default", f"ok:{payload}"


async def main() -> None:
    # ---- 测试 1：并行性（3 个各睡 0.2s 的分支，总耗时应远小于 0.6s）----
    sub = Flow(SleepNode(delay=0.2))
    parallel = ParallelNode(
        sub,
        split=lambda payload: payload,          # 输入本身就是列表
        join=lambda results: "|".join(results), # 汇总成字符串
    )
    start = time.perf_counter()
    action, merged = await parallel.exec(["a", "b", "c"])
    elapsed = time.perf_counter() - start

    assert merged == "done:a|done:b|done:c", f"结果或顺序错误: {merged!r}"
    assert elapsed < 0.45, f"耗时 {elapsed:.2f}s，看起来没有并行执行"

    # ---- 测试 2：可组合进 Flow（并行节点后接下一个节点）----
    class AppendNode(Node):
        async def exec(self, payload) -> NodeOutput:
            return "default", str(payload) + "!"

    parallel - "default" >> AppendNode()
    _, flow_result = await Flow(parallel).run(["x", "y"])
    assert flow_result == "done:x|done:y!", f"组合 Flow 结果错误: {flow_result!r}"

    # ---- 测试 3：容错（fail_fast=False，默认）----
    sub_fail = Flow(MaybeFailNode())
    parallel_tolerant = ParallelNode(sub_fail, split=lambda p: p)
    _, results = await parallel_tolerant.exec(["good", "bad"])
    # 好分支结果正常，坏分支的异常对象留在结果列表里
    assert results[0] == "ok:good", f"好分支结果错误: {results!r}"
    assert isinstance(results[1], RuntimeError), f"坏分支应保留异常对象: {results!r}"

    # ---- 测试 4：fail_fast=True 时任一分支失败立即抛出 ----
    parallel_strict = ParallelNode(sub_fail, split=lambda p: p, fail_fast=True)
    try:
        await parallel_strict.exec(["good", "bad"])
        raise AssertionError("fail_fast=True 时应抛出异常")
    except RuntimeError as exc:
        assert "分支执行失败" in str(exc)

    print("[OK] 并行节点测试通过：并行耗时 / 汇总 / 组合 / 容错 / fail_fast")


if __name__ == "__main__":
    asyncio.run(main())
