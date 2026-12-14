"""Node（编排步骤）+ Flow（编排器）。

采用全项目统一的 async 风格：

- **Node**：一个步骤。核心方法是 ``exec(payload) -> (action, next_payload)``。
  返回的 ``action`` 是个字符串，决定「下一步走哪个节点」，所以天然支持分支。
- **Flow**：编排器。拿着起始节点，按 ``action`` 链式往下走，直到没有后继节点。

链式语法（用 Python 运算符重载实现，读起来像流程图）：
    node_a - "action" >> node_b
    意思是：node_a 返回 "action" 时，跳转到 node_b。
"""
from __future__ import annotations

import asyncio
import time
from typing import Any

# 一个节点的执行结果：(下一步的 action, 传给下一个节点的数据)
NodeOutput = tuple[str, Any]


class Node:
    """一个编排步骤。子类覆写 ``exec`` 实现具体逻辑。"""

    def __init__(self, name: str = "", max_retries: int = 1, wait: float = 0.0) -> None:
        self.name = name or type(self).__name__
        # successors：action 字符串 -> 下一个节点
        self.successors: dict[str, "Node"] = {}
        # _pending_action：下一次用 >> 连接时，这条边对应的 action
        self._pending_action: str = "default"
        self.max_retries = max_retries   # 失败重试次数
        self.wait = wait                 # 每次重试前等待秒数

    # ---------- 子类实现 ----------

    async def exec(self, payload: Any) -> NodeOutput:
        """执行本节点的逻辑，返回 (action, 下一个节点收到的数据)。"""
        raise NotImplementedError

    # ---------- 带重试的执行 ----------

    async def _exec(self, payload: Any) -> NodeOutput:
        """带重试地执行 ``exec``。"""
        for attempt in range(self.max_retries):
            try:
                return await self.exec(payload)
            except Exception:
                # 最后一次还失败，就把异常抛出去
                if attempt == self.max_retries - 1:
                    raise
                if self.wait > 0:
                    await asyncio.sleep(self.wait)
        raise RuntimeError("Node._exec 不应走到这里")

    # ---------- 链式连线的语法糖 ----------

    def __sub__(self, action: str) -> "Node":
        """``node - "action"``：指定下一条边的 action。"""
        if not isinstance(action, str):
            raise TypeError("action 必须是字符串")
        self._pending_action = action or "default"
        return self

    def __rshift__(self, other: "Node") -> "Node":
        """``... >> next_node``：把当前节点连到下一个节点。"""
        self.successors[self._pending_action] = other
        self._pending_action = "default"   # 复位，供下次连线使用
        return other


class Flow:
    """编排器：从起始节点开始，按 action 依次执行节点。"""

    def __init__(self, start: Node | None = None) -> None:
        self.start = start

    async def run(self, payload: Any = None) -> NodeOutput:
        """运行整个流程，返回 (最后一个 action, 最后一个节点输出的数据)。"""
        current = self.start
        last_action = "default"
        while current is not None:
            # 执行当前节点，得到「下一步走哪条边」和「传给下一步的数据」
            last_action, payload = await current._exec(payload)
            # 沿着 action 找下一个节点；找不到就说明流程结束
            current = current.successors.get(last_action)
        return last_action, payload
