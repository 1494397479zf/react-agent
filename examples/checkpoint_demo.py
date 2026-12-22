"""checkpoint 断点续跑演示（不消耗 API）。

流程：n1 → n2 → n3
1. 第一次运行：n2 故意失败，n1 已成功，断点记录停在 n2；
2. 修复后用全新的 Flow 调 resume：n1 不再执行，从 n2 接着跑完。

用法（项目根目录）：
    python examples/checkpoint_demo.py
"""
from __future__ import annotations

import asyncio
import json
import sys

from react_agent.flow import CheckpointStore, Flow, Node
from react_agent.flow.node import NodeOutput

RUN_ID = "checkpoint-demo"
STORE_DIR = ".checkpoints"


class StepNode(Node):
    """打印自己被执行；fail=True 时模拟抛异常。"""

    def __init__(self, log: list[str], name: str, fail: bool = False, **kwargs) -> None:
        super().__init__(name=name, **kwargs)
        self.log = log
        self.fail = fail

    async def exec(self, payload) -> NodeOutput:
        self.log.append(self.name)
        print(f"  [执行] {self.name}（输入: {payload}）")
        if self.fail:
            raise RuntimeError(f"{self.name} 模拟失败")
        return "default", f"{payload}->{self.name}"


def build_flow(store: CheckpointStore, log: list[str], fail_n2: bool) -> Flow:
    n1 = StepNode(log, "n1")
    n2 = StepNode(log, "n2", fail=fail_n2, max_retries=1)
    n3 = StepNode(log, "n3")
    n1 >> n2 >> n3
    return Flow(n1, store=store)


async def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    store = CheckpointStore(STORE_DIR)
    store.delete(RUN_ID)   # 每次演示从头开始
    log: list[str] = []

    print("=== 第一次运行（n2 会失败）===")
    flow = build_flow(store, log, fail_n2=True)
    try:
        await flow.run("开始", checkpoint=RUN_ID)
    except RuntimeError as exc:
        print(f"  [中断] {exc}")

    print("  已执行节点:", log)
    record = store.load(RUN_ID)
    print(f"  断点记录: status={record['status']}, next_node={record['next_node']}, "
          f"steps={record['steps']}, payload={record['payload']!r}")

    print("\n=== 修复后 resume（从 n2 继续，n1 不重跑）===")
    flow2 = build_flow(store, log, fail_n2=False)
    action, result = await flow2.resume(RUN_ID)
    print("  恢复后累计执行记录:", log)
    print("  最终动作:", action)
    print("  最终结果:", result)
    print("  断点记录:", json.dumps(store.load(RUN_ID), ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
