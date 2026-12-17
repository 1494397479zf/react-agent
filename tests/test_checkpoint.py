"""Checkpoint 测试：不花 API 验证断点保存、失败后恢复、已完成不重跑等行为。

运行：
    .venv/Scripts/python.exe tests/test_checkpoint.py
"""
from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

from react_agent.flow import CheckpointStore, Flow, Node
from react_agent.flow.node import NodeOutput


class RecordNode(Node):
    """记录自己被调用了多少次；可选地在 should_fail 为真时抛异常。"""

    def __init__(self, calls: list[str], name: str, should_fail=None, **kwargs) -> None:
        super().__init__(name=name, **kwargs)
        self.calls = calls
        self.should_fail = should_fail

    async def exec(self, payload) -> NodeOutput:
        self.calls.append(self.name)
        if self.should_fail and self.should_fail():
            raise RuntimeError(f"{self.name} 执行失败")
        return "default", f"{payload}->{self.name}"


def build_flow(calls: list[str], state: dict, store: CheckpointStore) -> Flow:
    """构造 n1 → n2 → n3 的流程；state['fail_n2'] 控制 n2 是否失败。"""
    n1 = RecordNode(calls, "n1")
    n2 = RecordNode(calls, "n2", should_fail=lambda: state["fail_n2"])
    n3 = RecordNode(calls, "n3")
    n1 - "default" >> n2
    n2 >> n3
    return Flow(n1, store=store)


async def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        store = CheckpointStore(tmp)

        # ---- 测试 1：Store 基础操作 ----
        assert store.load("no-such-task") is None
        store.save("t", {"a": 1})
        assert store.load("t") == {"a": 1}
        store.delete("t")
        assert store.load("t") is None
        try:
            store.save("../evil", {"a": 1})
            raise AssertionError("非法 run_id 应报错")
        except ValueError:
            pass

        # ---- 测试 2：正常跑完 → done，再次 resume 不重跑 ----
        calls: list[str] = []
        state = {"fail_n2": False}
        flow = build_flow(calls, state, store)
        action, result = await flow.run("start", checkpoint="task-ok")
        assert result == "start->n1->n2->n3"
        assert calls == ["n1", "n2", "n3"]

        record = store.load("task-ok")
        assert record["status"] == "done" and record["next_node"] is None
        assert record["steps"] == 3 and record["payload"] == result

        # 用全新的 Flow 对象 resume：已经完成的流程不应再执行任何节点
        fresh_flow = build_flow(calls, state, store)
        action2, result2 = await fresh_flow.resume("task-ok")
        assert (action2, result2) == (action, result)
        assert calls == ["n1", "n2", "n3"], f"resume 不应重跑节点: {calls}"

        # ---- 测试 3：n2 失败 → resume 从 n2 重跑，n1 不重跑 ----
        calls2: list[str] = []
        state2 = {"fail_n2": True}
        flow2 = build_flow(calls2, state2, store)
        try:
            await flow2.run("start", checkpoint="task-fail")
            raise AssertionError("n2 应该抛异常")
        except RuntimeError:
            pass

        assert calls2 == ["n1", "n2"], f"失败时调用记录不对: {calls2}"
        rec = store.load("task-fail")
        assert rec["status"] == "failed"
        assert rec["next_node"] == "n2", f"应从失败的 n2 恢复: {rec}"
        assert rec["payload"] == "start->n1", f"payload 应是进入 n2 前的值: {rec}"
        assert rec["steps"] == 1

        # 故障修复后，用全新的 Flow 对象恢复（模拟进程重启）
        state2["fail_n2"] = False
        fresh2 = build_flow(calls2, state2, store)
        _, resumed = await fresh2.resume("task-fail")
        assert resumed == "start->n1->n2->n3", f"恢复后结果错误: {resumed}"
        assert calls2 == ["n1", "n2", "n2", "n3"], f"应只重跑 n2: {calls2}"
        assert calls2.count("n1") == 1, "n1 不应被重跑"
        assert store.load("task-fail")["status"] == "done"

        # ---- 测试 4：节点重名时拒绝使用 checkpoint ----
        dup_calls: list[str] = []
        d1 = RecordNode(dup_calls, "dup")
        d2 = RecordNode(dup_calls, "dup")
        d1 >> d2
        dup_flow = Flow(d1, store=store)
        try:
            await dup_flow.run("x", checkpoint="dup-task")
            raise AssertionError("节点重名应报错")
        except ValueError as exc:
            assert "重名" in str(exc)

        # ---- 测试 5：payload 不可 JSON 序列化时给出明确报错 ----
        try:
            store.save("bad-payload", {"payload": object()})
            raise AssertionError("不可序列化的 payload 应报错")
        except ValueError as exc:
            assert "JSON" in str(exc)

    print("[OK] Checkpoint 测试通过：保存 / 恢复 / 不重跑 / 重名校验 / 序列化校验")


if __name__ == "__main__":
    asyncio.run(main())
