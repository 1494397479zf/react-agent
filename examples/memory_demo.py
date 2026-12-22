"""记忆机制演示：跨进程保留对话记忆与长期记忆。

演示两阶段（分别用两个独立进程运行，模拟重启）：
  1. remember —— 告诉 agent 一些信息，让它用 remember 工具写入长期记忆
  2. ask      —— 新进程启动，agent 自动加载历史 + 用 recall 读取长期记忆后回答

用法（项目根目录）：
    python examples/memory_demo.py remember
    python examples/memory_demo.py ask
    python examples/memory_demo.py clear
"""
from __future__ import annotations

import asyncio
import shutil
import sys
from pathlib import Path

from dotenv import load_dotenv

from react_agent.agent.agent import Agent
from react_agent.agent.events import MessageUpdate, ToolExecutionEnd, ToolExecutionStart
from react_agent.agent.memory import MemoryStore
from react_agent.llm.factory import get_provider
from react_agent.tools.memory import make_memory_tools

MEMORY_DIR = Path(".memory") / "demo"

SYSTEM_PROMPT = (
    "你是一个有记忆的助手。可用工具：remember（把重要信息写入长期记忆）、"
    "recall（读取长期记忆）。需要记信息时调用 remember，需要回忆时调用 recall。"
)

# 两个阶段的任务文本（供 main 与 demo CLI 共用）
REMEMBER_TASK = (
    "请记住两件事（用 remember 工具保存）："
    "1) 我下周要去合肥出差；2) 我的回答偏好是尽量简洁。"
    "保存后用一句话确认。"
)
ASK_TASK = "我下周要去哪出差？我之前说的回答偏好是什么？请先 recall 长期记忆再回答。"


class TraceRenderer:
    """简单打印轨迹（流式文本 + 工具调用）。"""

    def __init__(self) -> None:
        self._printed = 0

    def __call__(self, event) -> None:
        if isinstance(event, MessageUpdate):
            text = event.message.content or ""
            if len(text) > self._printed:
                print(text[self._printed:], end="", flush=True)
                self._printed = len(text)
        elif isinstance(event, ToolExecutionStart):
            print(f"\n  [调用工具] {event.tool_name}({event.args})")
        elif isinstance(event, ToolExecutionEnd):
            print(f"  [工具结果] {event.result.content[:120]}")


async def run(task: str) -> None:
    load_dotenv()
    store = MemoryStore(MEMORY_DIR)
    provider = get_provider("deepseek")

    # 新建 Agent：传入 memory 后会自动从 session.jsonl 恢复历史消息
    agent = Agent(
        provider,
        tools=make_memory_tools(store),
        system_prompt=SYSTEM_PROMPT,
        memory=store,
    )
    agent.subscribe(TraceRenderer())

    print(f"已有历史消息: {len(agent.messages)} 条")
    print(f"长期记忆内容:\n{store.read_notes() or '(空)'}")
    print(f"\n任务: {task}\n")
    await agent.prompt(task)


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    if len(sys.argv) < 2 or sys.argv[1] not in ("remember", "ask", "clear"):
        print("用法: python examples/memory_demo.py [remember|ask|clear]")
        return

    mode = sys.argv[1]
    if mode == "clear":
        if MEMORY_DIR.exists():
            shutil.rmtree(MEMORY_DIR)
        print("已清空演示记忆目录:", MEMORY_DIR)
        return

    if mode == "remember":
        task = REMEMBER_TASK
    else:  # ask
        task = ASK_TASK

    asyncio.run(run(task))


if __name__ == "__main__":
    main()
