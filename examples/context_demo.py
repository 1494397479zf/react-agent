"""上下文管理演示：上下文超预算时自动做摘要压缩。

做法：手动放一段较早的对话历史，并把上下文上限设得很小（max_context_tokens=350），
触发摘要压缩——旧消息被压缩成 `[历史摘要]` 消息，再回答新问题。

用法（项目根目录）：
    python examples/context_demo.py
"""
from __future__ import annotations

import asyncio
import os
import sys

from dotenv import load_dotenv

from react_agent.agent.agent import Agent
from react_agent.agent.context import is_summary_message
from react_agent.agent.events import ContextTrimmed, MessageUpdate
from react_agent.agent.messages import Message, Role
from react_agent.llm.factory import get_provider

SYSTEM_PROMPT = "你是一个简洁的助手，请用中文回答。"

# 模拟一段较早的对话历史（内容较长，用来触发压缩）
OLD_HISTORY = [
    ("user", "项目背景：我们叫 react-agent，目标是手搓一个 ReAct Agent Harness，"
             "包含统一 LLM 接入层、ReAct 主循环、workflow 编排层、上下文管理和记忆机制。"),
    ("assistant", "明白：react-agent 是手搓的 ReAct Agent Harness，"
                  "包含接入层、主循环、编排层、上下文管理和记忆机制。"),
    ("user", "另外记住我的两个偏好：回答尽量简洁；代码注释要详细。我下周要去合肥出差。"),
    ("assistant", "好的，记下了：回答简洁、注释详细、下周去合肥出差。"),
]


class Renderer:
    """打印裁剪事件与流式回答。"""

    def __init__(self) -> None:
        self._printed = 0

    def __call__(self, event) -> None:
        if isinstance(event, ContextTrimmed):
            print(f"  ✂️ 触发上下文压缩：{event.messages_before} -> {event.messages_after} 条消息，"
                  f"估算 token {event.tokens_before} -> {event.tokens_after}")
        elif isinstance(event, MessageUpdate):
            text = event.message.content or ""
            if len(text) > self._printed:
                print(text[self._printed:], end="", flush=True)
                self._printed = len(text)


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
    agent = Agent(
        provider,
        system_prompt=SYSTEM_PROMPT,
        max_context_tokens=350,   # 故意设小，触发压缩
        reserve_tokens=150,       # 预算 = 350 - 150 = 200
        keep_recent=2,
        summarize_context=True,
    )

    # 放入较早的对话历史
    agent.messages = [Message.system(SYSTEM_PROMPT)]
    for role, content in OLD_HISTORY:
        if role == "user":
            agent.messages.append(Message.user(content))
        else:
            agent.messages.append(Message(role=Role.ASSISTANT, content=content, stop_reason="stop"))

    agent.subscribe(Renderer())

    print(f"压缩前历史消息数: {len(agent.messages)}")
    print("提问: 请用一句话总结之前聊到的项目目标和我的偏好。\n")
    await agent.prompt("请用一句话总结之前聊到的项目目标和我的偏好。")

    print("\n\n=== 压缩后的历史结构 ===")
    for m in agent.messages:
        mark = "（摘要消息）" if is_summary_message(m) else ""
        print(f"- [{m.role.value}]{mark} {(m.content or '')[:80]}")


if __name__ == "__main__":
    asyncio.run(main())
