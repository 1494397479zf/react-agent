"""交互式对话测试：不花 API 验证多轮上下文、内置命令、退出。

运行：
    .venv/Scripts/python.exe tests/test_chat.py
"""
from __future__ import annotations

import asyncio
import tempfile

from react_agent.agent.agent import Agent
from react_agent.agent.memory import MemoryStore
from react_agent.agent.messages import Message
from react_agent.chat import chat_loop
from react_agent.llm.base import LLMProvider
from react_agent.llm.types import LLMResponse


class ScriptedProvider(LLMProvider):
    """按脚本回答并记录每轮收到的 messages。"""

    def __init__(self, answers: list[str]) -> None:
        super().__init__(provider_name="fake")
        self.answers = list(answers)
        self.received: list[list[dict]] = []

    def get_default_model(self) -> str:
        return "fake-model"

    async def chat(self, messages, **kwargs) -> LLMResponse:
        return await self._next(messages)

    async def chat_stream(self, messages, tools=None, model=None, max_tokens=4096,
                          temperature=0.7, reasoning_effort=None, tool_choice=None,
                          on_content_delta=None, on_thinking_delta=None,
                          on_tool_call_delta=None) -> LLMResponse:
        return await self._next(messages)

    async def _next(self, messages) -> LLMResponse:
        self.received.append(messages)
        return LLMResponse(content=self.answers.pop(0), finish_reason="stop")


def make_input(items: list[str]):
    """模拟终端输入：每次返回下一行。"""
    iterator = iter(items)

    def input_fn(_prompt: str = "") -> str:
        return next(iterator)

    return input_fn


async def main() -> None:
    # ---- 1. 多轮对话：第二轮请求能看到第一轮的历史 ----
    provider = ScriptedProvider(["你好，我是助手", "你刚才问我叫什么"])
    agent = Agent(provider, system_prompt="测试助手")

    outputs: list[str] = []
    await chat_loop(
        agent,
        input_fn=make_input(["我叫小明", "我刚才说了什么？", "exit"]),
        print_fn=outputs.append,
    )

    assert len(provider.received) == 2, f"应进行两轮对话，实际 {len(provider.received)}"
    second = provider.received[1]
    contents = [m.get("content") or "" for m in second]
    assert "我叫小明" in contents, "第二轮请求应带上第一轮的用户消息"
    assert "你好，我是助手" in contents, "第二轮请求应带上第一轮的助手回答"
    assert "我刚才说了什么？" in contents
    assert any("再见" in o for o in outputs)

    # ---- 2. 内置命令：/memory 查看、/clear 清空历史 ----
    with tempfile.TemporaryDirectory() as tmp:
        store = MemoryStore(tmp)
        store.add_note("用户偏好简洁回答")
        provider2 = ScriptedProvider(["好的"])
        agent2 = Agent(provider2, system_prompt="测试助手", memory=store)
        # 先模拟有一段历史，/clear 之后应该被清空
        agent2.messages = [Message.system("测试助手")]
        store.append_messages(agent2.messages)

        outputs2: list[str] = []
        await chat_loop(
            agent2,
            input_fn=make_input(["/help", "/memory", "/clear", "exit"]),
            print_fn=outputs2.append,
        )
        joined = "\n".join(outputs2)
        assert "/clear" in joined, "/help 应输出帮助"
        assert "用户偏好简洁回答" in joined, "/memory 应显示长期记忆"
        assert "已清空" in joined, "/clear 应提示已清空"
        assert agent2.messages == [], "/clear 后内存历史应为空"
        assert store.load_messages() == [], "/clear 后会话记忆文件应清空"
        assert "用户偏好简洁回答" in store.read_notes(), "/clear 不应清掉长期记忆"
        assert provider2.received == [], "只输入命令不应调用模型"

    print("[OK] 交互式对话测试通过：多轮上下文 / 内置命令 / 退出")


if __name__ == "__main__":
    asyncio.run(main())
