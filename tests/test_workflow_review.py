"""审核-修订循环测试：不花 API 验证分支、循环与次数上限。

运行：
    .venv/Scripts/python.exe tests/test_workflow_review.py
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

# 允许复用 examples 里的节点（把它们当作演示代码导入）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "examples"))

from workflow_review_demo import (  # noqa: E402
    DraftNode,
    RetryCheckNode,
    ReviewNode,
    State,
)

from react_agent.flow import Flow  # noqa: E402
from react_agent.llm.base import LLMProvider  # noqa: E402
from react_agent.llm.types import LLMResponse  # noqa: E402


class StubProvider(LLMProvider):
    """按脚本返回预设草稿的假 provider。"""

    def __init__(self, drafts: list[str]) -> None:
        super().__init__(provider_name="stub")
        self.drafts = list(drafts)
        self.calls = 0

    def get_default_model(self) -> str:
        return "stub-model"

    async def chat(self, messages, **kwargs) -> LLMResponse:
        i = min(self.calls, len(self.drafts) - 1)
        self.calls += 1
        return LLMResponse(content=self.drafts[i], finish_reason="stop")


# 一版「能通过审核」的好草稿：分点、80 字以上、提到推理和工具
GOOD = (
    "1. 定义：ReAct 是 Reasoning 与 Acting 结合的方法。\n"
    "2. 原理：模型交替进行推理和行动，每一步先思考再调用工具，根据结果继续推理。\n"
    "3. 应用：适合需要查询、计算、操作文件等外部工具配合的自主任务，"
    "能够通过工具反馈不断修正下一步决策，形成完整的闭环流程。"
)
BAD = "ReAct 是一种方法。"


def build_flow(provider: StubProvider, state: State) -> Flow:
    draft = DraftNode(provider, state, name="draft", max_retries=1)
    review = ReviewNode(state, name="review")
    retry_check = RetryCheckNode(state, name="retry_check", max_attempts=3)
    draft - "review" >> review
    review - "revise" >> retry_check
    retry_check - "rewrite" >> draft
    return Flow(draft)


async def main() -> None:
    # Windows 控制台默认 GBK，输出中文/符号前切 UTF-8
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    # ---- 场景 1：第一版不合格，第二版通过（循环一次）----
    p1 = StubProvider([BAD, GOOD])
    state1 = State()
    action, result = await build_flow(p1, state1).run(None)
    assert action == "pass", f"期望 pass，实际 {action!r}"
    assert state1.attempts == 2, f"期望尝试 2 次，实际 {state1.attempts}"
    assert p1.calls == 2

    # ---- 场景 2：一直不合格，到 3 次上限走 give_up ----
    p2 = StubProvider([BAD])
    state2 = State()
    action, result = await build_flow(p2, state2).run(None)
    assert action == "give_up", f"期望 give_up，实际 {action!r}"
    assert state2.attempts == 3, f"期望 3 次后停止，实际 {state2.attempts}"
    assert p2.calls == 3

    print("[OK] 审核-修订循环测试通过：分支 / 循环 / 次数上限 均正确")


if __name__ == "__main__":
    asyncio.run(main())
