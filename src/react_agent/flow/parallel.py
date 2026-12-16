"""并行节点 ParallelNode：把一份任务拆成多份，并行跑同一条子流程，再汇总。

用法：
    parallel = ParallelNode(
        subflow,                          # 对每个 item 都要跑的子流程
        split=lambda payload: [...],      # 怎么把输入拆成多个 item
        join=lambda results: ...,         # 怎么把子结果汇总（缺省直接返回列表）
        next_action="...",                # 结束后走哪条边
    )

注意：并行分支内部必须是**无状态**节点（如 LLMNode / ToolNode）。
多个分支会并发执行、在 await 处交错；如果共用可变状态会互相串扰。
"""
from __future__ import annotations

import asyncio
from typing import Any, Callable

from .node import Flow, Node, NodeOutput

# split：一个输入 → 一批子输入
SplitFn = Callable[[Any], list[Any]]
# join：一批子结果 → 一个汇总结果
JoinFn = Callable[[list[Any]], Any]


class ParallelNode(Node):
    """并行节点：把 payload 拆成多份，对每份并行跑同一条子流程，再汇总结果。"""

    def __init__(
        self,
        subflow: Flow,
        *,
        split: SplitFn,
        join: JoinFn | None = None,
        next_action: str = "default",
        fail_fast: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.subflow = subflow          # 每个分支都跑的子流程
        self.split = split              # 拆分函数
        self.join = join                # 汇总函数（None = 直接返回结果列表）
        self.next_action = next_action  # 并行结束后返回的 action
        self.fail_fast = fail_fast      # True = 任一分支出错就整体抛异常

    async def _run_branch(self, item: Any) -> Any:
        """跑一个分支：对单个 item 执行子流程，返回子流程的最终 payload。"""
        _, value = await self.subflow.run(item)
        return value

    async def exec(self, payload: Any) -> NodeOutput:
        """拆 → 并行执行 → 汇总。"""
        items = list(self.split(payload))

        # asyncio.gather 会并发调度所有分支：
        # - fail_fast=True：任一分支抛异常，gather 立刻整体失败
        # - fail_fast=False：return_exceptions=True，把异常对象也当作一条结果收集，
        #   不拖垮其他分支，由 join 决定怎么处理
        if self.fail_fast:
            results = await asyncio.gather(*(self._run_branch(item) for item in items))
        else:
            results = await asyncio.gather(
                *(self._run_branch(item) for item in items),
                return_exceptions=True,
            )

        # 汇总：没有 join 时直接返回结果列表
        merged = self.join(results) if self.join is not None else results
        return self.next_action, merged
