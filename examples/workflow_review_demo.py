"""workflow 编排演示（复杂流程）：写作 → 审核 → 修订循环 → 保存 → 总结。

流程结构：

        ┌──────── feedback ────────┐
        ▼                          │
    DraftNode ──"review"──▶ ReviewNode ──"pass"──▶ SaveNode ──"done"──▶ SummarizeNode(LLMNode)
                                  │
                                  └─"revise"──▶ RetryCheckNode ──"rewrite"──▶ (回到 DraftNode)
                                                      └─"give_up"──▶ FallbackNode

演示的编排能力：
- 分支：审核通过走 pass，不通过走 revise
- 循环：不通过时带着审核意见回到 DraftNode 重写，最多 3 次
- 回退：超过次数走 give_up 分支
- 多种节点：自定义节点 + 调用工具的节点 + 内置 LLMNode

用法（项目根目录）：
    python examples/workflow_review_demo.py
"""
from __future__ import annotations

import asyncio
import os
import sys

from dotenv import load_dotenv

from react_agent.flow import Flow, LLMNode, Node
from react_agent.flow.node import NodeOutput
from react_agent.llm.factory import get_provider
from react_agent.tools import write

MAX_ATTEMPTS = 3
OUTPUT_FILE = "notes/essay.txt"

DRAFT_SYSTEM = "你是一名写作者，请按要求完成写作。"
REVIEW_SYSTEM = "你是一名严格的编辑。"          # （审核规则在 ReviewNode 里用确定性规则实现）
SUMMARIZE_SYSTEM = "你是一个简洁的助手，请用一句话总结下面这篇文章。"


class State:
    """节点间共享的流程状态（类似工作流里的共享上下文）。"""

    def __init__(self) -> None:
        self.attempts = 0       # 已生成草稿的次数
        self.feedback = ""      # 上一轮审核意见
        self.essay = ""         # 最近一版草稿


class DraftNode(Node):
    """起草/重写节点：调用模型生成一版草稿，若有审核意见则带上它修改。"""

    def __init__(self, provider, state: State, **kwargs) -> None:
        super().__init__(**kwargs)
        self.provider = provider
        self.state = state

    async def exec(self, payload) -> NodeOutput:
        self.state.attempts += 1
        user = "请写一段介绍 ReAct 的文章。"
        if self.state.feedback:
            user += f"\n上一版审核意见：{self.state.feedback}\n请根据意见修改。"
        resp = await self.provider.chat_with_retry(messages=[
            {"role": "system", "content": DRAFT_SYSTEM},
            {"role": "user", "content": user},
        ])
        draft = resp.content or ""
        self.state.essay = draft
        print(f"  [DraftNode] 第 {self.state.attempts} 版草稿，共 {len(draft)} 字")
        return "review", draft


class ReviewNode(Node):
    """审核节点：用确定性规则检查草稿，通过返回 pass，否则给出反馈返回 revise。"""

    def __init__(self, state: State, **kwargs) -> None:
        super().__init__(**kwargs)
        self.state = state

    async def exec(self, payload) -> NodeOutput:
        text = str(payload)
        problems: list[str] = []

        # 规则 1：要分点（出现 1. / 1、这类编号）
        if not any(mark in text for mark in ("1.", "1、", "①", "1）")):
            problems.append("请分点列出（使用 1. 2. 3. 的编号）")
        # 规则 2：篇幅至少 80 字
        if len(text) < 80:
            problems.append("篇幅太短，请至少写 80 字")
        # 规则 3：提到核心概念与工具调用
        if "工具" not in text:
            problems.append("要提到工具调用")
        if "Reasoning" not in text and "推理" not in text:
            problems.append("要提到 Reasoning（推理）")

        if problems:
            self.state.feedback = "；".join(problems)
            print(f"  [ReviewNode] 不通过：{self.state.feedback}")
            return "revise", self.state.feedback

        print("  [ReviewNode] 通过 ✓")
        return "pass", text


class RetryCheckNode(Node):
    """重试判断节点：还没到次数上限就回去重写，否则放弃走回退分支。"""

    def __init__(self, state: State, max_attempts: int = MAX_ATTEMPTS, **kwargs) -> None:
        super().__init__(**kwargs)
        self.state = state
        self.max_attempts = max_attempts

    async def exec(self, payload) -> NodeOutput:
        if self.state.attempts >= self.max_attempts:
            print(f"  [RetryCheckNode] 已达上限 {self.max_attempts} 次，放弃")
            return "give_up", self.state.feedback
        print("  [RetryCheckNode] 回到 DraftNode 重写")
        return "rewrite", self.state.feedback


class SaveNode(Node):
    """保存节点：用 write 工具把通过审核的文章写入文件。"""

    def __init__(self, path: str, **kwargs) -> None:
        super().__init__(**kwargs)
        self.path = path

    async def exec(self, payload) -> NodeOutput:
        params = write.validate({"path": self.path, "content": str(payload)})
        result = await write.execute("save", params)
        if result.is_error:
            raise RuntimeError(result.content)
        print(f"  [SaveNode] {result.content}")
        return "done", str(payload)


class FallbackNode(Node):
    """回退节点：超过重试次数仍未通过审核时走到这里。"""

    async def exec(self, payload) -> NodeOutput:
        return "default", f"未能在 {MAX_ATTEMPTS} 次内通过审核，最后一次问题：{payload}"


async def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    load_dotenv()
    if not os.environ.get("DEEPSEEK_API_KEY"):
        print("⚠️  请先设置 DEEPSEEK_API_KEY")
        sys.exit(1)

    provider = get_provider("deepseek")
    state = State()

    # 1. 创建节点
    draft = DraftNode(provider, state, name="draft", max_retries=2, wait=1.0)
    review = ReviewNode(state, name="review")
    retry_check = RetryCheckNode(state, name="retry_check")
    save = SaveNode(OUTPUT_FILE, name="save")
    summarize = LLMNode(provider, system_prompt=SUMMARIZE_SYSTEM, next_action="default", name="summarize")
    fallback = FallbackNode(name="fallback")

    # 2. 连线（分支 + 循环 + 回退）
    draft - "review" >> review
    review - "pass" >> save
    review - "revise" >> retry_check
    retry_check - "rewrite" >> draft
    retry_check - "give_up" >> fallback
    save - "done" >> summarize

    # 3. 运行
    print("开始运行审核-修订 workflow：")
    flow = Flow(draft)
    action, result = await flow.run("写一段介绍 ReAct 的文章")
    print(f"\n最终动作: {action}")
    print(f"最终结果: {result}")


if __name__ == "__main__":
    asyncio.run(main())
