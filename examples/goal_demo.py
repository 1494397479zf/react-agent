"""目标驱动（GoalHook）演示：围绕目标持续运行，完成判断后自动结束。

目标：读取 purpose.md，提取课题名称并写入 notes/goal.txt。
完成判定有两条（满足其一）：
1. 模型调用 goal_complete 工具；
2. 自定义 checker 检查到 notes/goal.txt 已生成且包含 "ReAct"。

用法（项目根目录）：
    python -m react_agent demo run goal
    # 或 python examples/goal_demo.py
"""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from react_agent.agent.agent import Agent
from react_agent.agent.hook_presets import GoalHook
from react_agent.chat import ChatRenderer
from react_agent.llm.factory import get_provider
from react_agent.tools import bash, read, write

GOAL = "读取 purpose.md，提取其中的课题名称并写入 notes/goal.txt"
TARGET_FILE = "notes/goal.txt"

SYSTEM_PROMPT = (
    "你是一个会使用工具的助手。可用工具：read（读文件）、write（新建/覆盖文件）、"
    "bash（执行 shell 命令）、goal_complete（确认目标完成）。"
    "请严格按用户给出的步骤完成目标，确认完成后调用 goal_complete 工具结束任务。"
)

TASK_PROMPT = (
    f"请按步骤完成目标：\n"
    f"1) 用 read 读取 purpose.md；\n"
    f"2) 用 write 把提取到的课题名称写入 {TARGET_FILE}；\n"
    f"3) 调用 goal_complete(summary='已写入 {TARGET_FILE}') 结束任务。"
)


def checker(ctx) -> bool:
    """自定义完成检查：目标文件存在且包含 ReAct。"""
    path = Path(TARGET_FILE)
    return path.exists() and "ReAct" in path.read_text(encoding="utf-8", errors="ignore")


async def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    load_dotenv()
    if not os.environ.get("DEEPSEEK_API_KEY"):
        print("⚠️  请先设置 DEEPSEEK_API_KEY")
        sys.exit(1)

    # 每次演示从干净状态开始
    target = Path(TARGET_FILE)
    if target.exists():
        target.unlink()

    provider = get_provider("deepseek")
    # 这里演示「模型调用 goal_complete 工具」这条完成判定路径（checker 作为可选扩展见 docs）
    goal = GoalHook(GOAL, max_reminders=5)

    agent = Agent(
        provider,
        tools=[read, write, bash, *goal.tools()],   # 把 goal_complete 工具注册进来
        system_prompt=SYSTEM_PROMPT,
        after_tool_call=goal.after_tool_call,       # 识别 goal_complete 调用
        finish_turn=goal.finish_turn,               # 未完成 → 提醒并继续
        max_steps=12,
    )
    agent.subscribe(ChatRenderer())

    print(f"🎯 目标: {GOAL}")
    print("=" * 60)
    await agent.prompt(TASK_PROMPT)
    print("\n" + "=" * 60)
    print(f"目标是否完成: {goal.completed}")
    print(f"完成说明: {goal.completed_summary or '（由检查器判定完成 / 模型未调用 goal_complete）'}")
    print(f"目标提醒次数: {goal.reminders_sent}")
    if target.exists():
        print(f"目标文件内容: {target.read_text(encoding='utf-8').strip()}")


if __name__ == "__main__":
    asyncio.run(main())
