"""交互式对话 CLI：多轮问答式的 ReAct Agent。

用法（项目根目录）：
    python -m react_agent chat

进入后直接输入问题即可，支持多轮连续对话、实时流式输出、工具调用轨迹。
内置命令：
    /help    查看帮助
    /clear   清空对话历史（长期记忆保留）
    /memory  查看长期记忆
    exit / quit / Ctrl+C  退出（对话历史保存在 .memory/chat，下次启动自动恢复）
"""
from __future__ import annotations

import asyncio
import os
import sys

from dotenv import load_dotenv

from .agent.agent import Agent
from .agent.events import (
    ContextTrimmed,
    MessageUpdate,
    ToolExecutionEnd,
    ToolExecutionStart,
    TurnStart,
)
from .agent.memory import MemoryStore
from .llm.factory import get_provider
from .tools import bash, edit, read, write
from .tools.memory import make_memory_tools

MEMORY_DIR = ".memory/chat"

SYSTEM_PROMPT = (
    "你是一个会使用工具的助手。可用工具：read（读文件）、write（新建/覆盖文件）、"
    "edit（局部替换）、bash（执行 shell 命令）、remember（写入长期记忆）、"
    "recall（读取长期记忆）。按需调用工具，根据工具结果继续推理，"
    "最后用中文给出简洁的最终答案；需要记住的要点用 remember 保存。"
)


class ChatRenderer:
    """把事件渲染成对话界面：👤 提问 → 工具调用 → 流式回答。"""

    def __init__(self) -> None:
        self._printed = 0          # 本轮已打印的正文长度
        self._prefix_printed = False

    def __call__(self, event) -> None:
        if isinstance(event, TurnStart):
            self._printed = 0
            self._prefix_printed = False
        elif isinstance(event, MessageUpdate):
            content = event.message.content or ""
            if len(content) > self._printed:
                if not self._prefix_printed:
                    print("\n🤖 助手: ", end="", flush=True)
                    self._prefix_printed = True
                print(content[self._printed:], end="", flush=True)
                self._printed = len(content)
        elif isinstance(event, ToolExecutionStart):
            print(f"\n  🔧 调用工具: {event.tool_name}({event.args})")
        elif isinstance(event, ToolExecutionEnd):
            mark = "✗" if event.is_error else "✓"
            print(f"\n  {mark} 工具结果: {event.result.content[:200]}")
        elif isinstance(event, ContextTrimmed):
            print(f"\n  ✂️ 上下文裁剪: {event.messages_before} -> {event.messages_after} 条消息"
                  f"（估算 token {event.tokens_before} -> {event.tokens_after}）")


HELP_TEXT = """可用命令：
  /help     查看帮助
  /clear    清空对话历史（长期记忆保留）
  /memory   查看长期记忆
  exit / quit / q   退出
直接输入问题即可开始对话"""


async def chat_loop(agent: Agent, input_fn=input, print_fn=print) -> None:
    """多轮对话循环：读输入 → 调用 agent.prompt → 继续。

    ``input_fn`` / ``print_fn`` 可注入，方便测试。
    """
    while True:
        try:
            text = await asyncio.to_thread(input_fn, "\n👤 你: ")
        except (EOFError, KeyboardInterrupt):
            print_fn("\n👋 再见！")
            break

        text = text.strip()
        if not text:
            continue

        if text.lower() in ("exit", "quit", "q", "/exit", "/quit"):
            print_fn("👋 再见！")
            break
        if text == "/help":
            print_fn(HELP_TEXT)
            continue
        if text == "/clear":
            agent.reset()
            if agent.memory is not None:
                agent.memory.clear_history()
            print_fn("🧹 已清空对话历史（长期记忆保留）")
            continue
        if text == "/memory":
            notes = agent.memory.read_notes() if agent.memory is not None else ""
            print_fn("📝 长期记忆:\n" + (notes.strip() or "(空)"))
            continue

        try:
            await agent.prompt(text)
        except KeyboardInterrupt:
            print_fn("\n(已中断本轮回答)")
        except Exception as exc:
            print_fn(f"\n⚠️ 出错: {exc}")


def build_chat_agent() -> Agent:
    """构造交互式对话使用的 Agent（带工具 + 记忆 + 上下文管理）。"""
    provider = get_provider("deepseek")
    store = MemoryStore(MEMORY_DIR)
    agent = Agent(
        provider,
        tools=[read, write, edit, bash, *make_memory_tools(store)],
        system_prompt=SYSTEM_PROMPT,
        memory=store,   # 对话记忆：启动自动加载历史，每轮追加保存
    )
    agent.subscribe(ChatRenderer())
    return agent


async def run_chat() -> None:
    """运行交互式对话（供 demo_cli 异步调用）。"""
    load_dotenv()
    if not os.environ.get("DEEPSEEK_API_KEY"):
        print("⚠️  请先设置 DEEPSEEK_API_KEY（复制 .env.example 为 .env 并填入）")
        return

    agent = build_chat_agent()
    print("=" * 60)
    print("🤖 react-agent 交互式对话")
    print("   工具: read / write / edit / bash / remember / recall")
    print("   输入 /help 查看命令，exit 退出")
    if agent.messages:
        print(f"   （已恢复上次对话 {len(agent.messages)} 条消息）")
    print("=" * 60)
    await chat_loop(agent)


def main(argv: list[str] | None = None) -> None:
    """入口：python -m react_agent chat"""
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    # 管道/重定向输入时（非终端），Windows 下 stdin 默认不是 UTF-8，统一按 UTF-8 读
    try:
        if not sys.stdin.isatty():
            sys.stdin.reconfigure(encoding="utf-8")
    except Exception:
        pass
    try:
        asyncio.run(run_chat())
    except KeyboardInterrupt:
        print("\n👋 再见！")


if __name__ == "__main__":
    main()
