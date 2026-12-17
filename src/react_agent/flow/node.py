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
from datetime import datetime
from typing import Any

from .checkpoint import CheckpointStore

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
    """编排器：从起始节点开始，按 action 依次执行节点。

    可选 checkpoint 支持：``run(payload, checkpoint="任务id")`` 会在每个节点执行完后
    保存进度到 JSON 文件；中断后用 ``resume("任务id")`` 从断点继续。
    """

    def __init__(self, start: Node | None = None, store: CheckpointStore | None = None) -> None:
        self.start = start
        # checkpoint 的存储位置（默认 .checkpoints/ 目录）
        self.store = store or CheckpointStore()

    def _node_map(self) -> dict[str, Node]:
        """遍历 Flow 的所有节点，建立「节点名 → 节点」映射。

        使用 checkpoint 时必须靠名字找回断点节点，所以要求节点名唯一。
        """
        mapping: dict[str, Node] = {}
        seen: set[int] = set()
        stack: list[Node] = [self.start] if self.start is not None else []
        while stack:
            node = stack.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            if node.name in mapping and mapping[node.name] is not node:
                raise ValueError(f"使用 checkpoint 时节点名必须唯一，发现重名节点: {node.name!r}")
            mapping[node.name] = node
            stack.extend(node.successors.values())
        return mapping

    def _save(
        self, run_id: str, status: str, next_node: str | None,
        last_action: str, payload: Any, steps: int,
    ) -> None:
        """写一条 checkpoint 记录。"""
        self.store.save(run_id, {
            "run_id": run_id,
            "status": status,             # running / done / failed
            "next_node": next_node,       # 下一个要执行的节点名；None 表示流程已结束
            "last_action": last_action,
            "payload": payload,
            "steps": steps,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        })

    async def _loop(
        self,
        current: Node | None,
        payload: Any,
        last_action: str,
        steps: int,
        run_id: str | None,
    ) -> NodeOutput:
        """核心执行循环；run_id 不为空时，每执行完一个节点就保存 checkpoint。"""
        while current is not None:
            try:
                # 执行当前节点，得到「下一步走哪条边」和「传给下一步的数据」
                last_action, payload = await current._exec(payload)
            except Exception:
                # 节点失败：记录下「要从这个节点重新开始」，然后继续往上抛异常。
                # 此时 payload 还是进入该节点前的输入（await 没返回，没有重新赋值）。
                if run_id is not None:
                    self._save(run_id, "failed", current.name, last_action, payload, steps)
                raise

            steps += 1
            next_node = current.successors.get(last_action)   # 找不到后继 → 流程结束

            if run_id is not None:
                if next_node is None:
                    self._save(run_id, "done", None, last_action, payload, steps)
                else:
                    self._save(run_id, "running", next_node.name, last_action, payload, steps)

            current = next_node
        return last_action, payload

    async def run(self, payload: Any = None, checkpoint: str | None = None) -> NodeOutput:
        """运行整个流程，返回 (最后一个 action, 最后一个节点输出的数据)。

        ``checkpoint`` 给一个任务 id 时，每个节点执行完都会保存进度；
        下次可用 ``resume(任务id)`` 继续。
        """
        if checkpoint is None:
            return await self._loop(self.start, payload, "default", 0, None)

        # 先校验节点名唯一（重名会在恢复时找不到正确节点）
        self._node_map()

        if self.start is None:
            self._save(checkpoint, "done", None, "default", payload, 0)
            return "default", payload

        # 保存初始记录（还没执行任何节点）
        self._save(checkpoint, "running", self.start.name, "default", payload, 0)
        return await self._loop(self.start, payload, "default", 0, checkpoint)

    async def resume(self, run_id: str) -> NodeOutput:
        """从 checkpoint 继续运行：从上次保存的 next_node 接着跑。"""
        record = self.store.load(run_id)
        if record is None:
            raise ValueError(f"找不到断点记录: {run_id!r}")

        # 已经跑完的流程：直接返回最后的结果，不重复执行节点
        if record.get("status") == "done" or record.get("next_node") is None:
            return record.get("last_action", "default"), record.get("payload")

        node_map = self._node_map()
        next_name = record["next_node"]
        node = node_map.get(next_name)
        if node is None:
            raise ValueError(f"断点记录中的节点 {next_name!r} 在当前 Flow 中不存在")

        return await self._loop(
            node,
            record.get("payload"),
            record.get("last_action", "default"),
            int(record.get("steps", 0)),
            run_id,
        )
