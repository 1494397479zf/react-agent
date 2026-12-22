"""命令行入口：跑一个带工具的多步 ReAct 演示，并打印决策轨迹。

用法：
    python -m react_agent "你的任务"
或直接：
    python -m react_agent
（不传任务时用内置的默认演示任务）
"""
from __future__ import annotations

import asyncio
import os
import sys

from dotenv import load_dotenv

from .agent.agent import Agent
from .agent.events import ContextTrimmed, MessageUpdate, ToolExecutionEnd, ToolExecutionStart, TurnEnd, TurnStart
from .llm.factory import get_provider
from .tools import bash, edit, read, write

# 系统提示词：告诉模型「你有这些工具可用，该用时就用」
SYSTEM_PROMPT = (
    "你是一个会使用工具的助手。可用工具：read（读文件）、write（新建/覆盖文件）、"
    "edit（局部替换）、bash（执行 shell 命令）。"
    "按需调用工具，根据工具结果继续推理，最后用中文给出简洁的最终答案。"
)


class TraceRenderer:
    """把事件流渲染成易读的轨迹。

    因为流式是「一段一段」来的，而 MessageUpdate 每次都带完整内容，
    所以这里记一个已打印长度，只打印新增的部分，避免重复输出。
    """

    def __init__(self) -> None:
        self._content_len = 0

    def __call__(self, event) -> None:
        if isinstance(event, TurnStart):
            # 新一轮开始，重置打印进度
            self._content_len = 0
            print("\n" + "=" * 60)
        elif isinstance(event, MessageUpdate):
            # 只打印正文增量（实现「逐字输出」效果）
            content = event.message.content or ""
            if len(content) > self._content_len:
                print(content[self._content_len:], end="", flush=True)
                self._content_len = len(content)
        elif isinstance(event, ToolExecutionStart):
            print(f"\n\n  🔧 调用工具: {event.tool_name}({event.args})")
        elif isinstance(event, ContextTrimmed):
            print(f"\n\n  ✂️ 上下文裁剪: {event.messages_before} -> {event.messages_after} 条消息"
                  f"（估算 token {event.tokens_before} -> {event.tokens_after}）")
        elif isinstance(event, ToolExecutionEnd):
            mark = "✗" if event.is_error else "✓"
            print(f"\n  {mark} 工具结果: {event.result.content[:200]}")
        elif isinstance(event, TurnEnd):
            print("\n" + "=" * 60)


async def run(prompt: str) -> None:
    """跑一次完整演示。"""
    provider = get_provider("deepseek")
    agent = Agent(
        provider,
        tools=[read, write, edit, bash],
        system_prompt=SYSTEM_PROMPT,
    )
    agent.subscribe(TraceRenderer())

    print(f"👤 任务: {prompt}")
    await agent.prompt(prompt)
    print("\n\n--- 完成 ---")


def main() -> None:
    """入口：读 .env、解析任务、跑演示。"""
    # Windows 下控制台默认 GBK，输出不了 emoji；强制用 UTF-8 输出
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass  # 某些环境下 stdout 不可重配，忽略即可

    # 支持 `python -m react_agent demo ...` 进入统一演示 CLI
    argv = sys.argv[1:]
    if argv and argv[0] == "demo":
        from .demo_cli import main as demo_main
        demo_main(argv[1:])
        return

    # 支持 `python -m react_agent chat` 进入交互式对话
    if argv and argv[0] == "chat":
        from .chat import main as chat_main
        chat_main(argv[1:])
        return

    load_dotenv()  # 从项目根目录的 .env 读取 DEEPSEEK_API_KEY 等

    if not os.environ.get("DEEPSEEK_API_KEY"):
        print("⚠️  请先设置 DEEPSEEK_API_KEY（可复制 .env.example 为 .env 并填入）")
        sys.exit(1)

    # 任务来自命令行参数；没有则用默认演示任务
    prompt = " ".join(sys.argv[1:]) or (
        "读取 purpose.md 的内容；"
        "然后在 notes 目录下创建 hello.txt，把 purpose.md 的内容写进去；"
        "最后用 bash 查看 notes 目录下的文件。"
    )
    asyncio.run(run(prompt))


if __name__ == "__main__":
    main()
