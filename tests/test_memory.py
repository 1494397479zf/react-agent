"""记忆机制测试：序列化、对话记忆持久化、长期记忆与记忆工具、跨 Agent 恢复。

运行：
    .venv/Scripts/python.exe tests/test_memory.py
"""
from __future__ import annotations

import asyncio
import tempfile

from react_agent.agent.agent import Agent
from react_agent.agent.memory import MemoryStore, dict_to_message, message_to_dict
from react_agent.agent.messages import Message, Role
from react_agent.llm.base import LLMProvider
from react_agent.llm.types import LLMResponse, ToolCallRequest, Usage
from react_agent.tools.memory import make_memory_tools


class ScriptedProvider(LLMProvider):
    """按脚本返回预设响应，并记录收到的 messages。"""

    def __init__(self, script: list[LLMResponse]) -> None:
        super().__init__(provider_name="fake")
        self.script = list(script)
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
        return self.script.pop(0)


async def main() -> None:
    # ---- 1. Message <-> dict 往返序列化 ----
    assistant = Message(
        role=Role.ASSISTANT, content="回答", reasoning_content="思考",
        stop_reason="tool_calls",
        usage=Usage(input_tokens=10, output_tokens=5, total_tokens=15),
        tool_calls=[ToolCallRequest(id="c1", name="read", arguments={"path": "a.txt"})],
    )
    restored = dict_to_message(message_to_dict(assistant))
    assert restored.role == Role.ASSISTANT and restored.content == "回答"
    assert restored.reasoning_content == "思考" and restored.stop_reason == "tool_calls"
    assert restored.usage.total_tokens == 15
    assert restored.tool_calls[0].id == "c1" and restored.tool_calls[0].arguments == {"path": "a.txt"}

    tool_msg = Message.tool("结果", "c1", "read", is_error=True)
    restored_tool = dict_to_message(message_to_dict(tool_msg))
    assert restored_tool.tool_call_id == "c1" and restored_tool.tool_name == "read"
    assert restored_tool.is_error is True

    # ---- 2. MemoryStore：对话记忆 + 长期记忆 ----
    with tempfile.TemporaryDirectory() as tmp:
        store = MemoryStore(tmp)
        assert store.load_messages() == []
        assert store.read_notes() == ""

        store.append_messages([Message.user("第一句")])
        store.append_messages([Message.user("第二句")])   # 追加
        loaded = store.load_messages()
        assert [m.content for m in loaded] == ["第一句", "第二句"]

        store.add_note("用户喜欢简洁回答")
        store.add_note("用户下周去合肥出差")
        notes = store.read_notes()
        assert "用户喜欢简洁回答" in notes and "用户下周去合肥出差" in notes

        # 新建一个 store 指向同一目录（模拟重启）仍能读到
        store2 = MemoryStore(tmp)
        assert [m.content for m in store2.load_messages()] == ["第一句", "第二句"]
        assert "用户下周去合肥出差" in store2.read_notes()

        store.write_notes("# 重写\n\n- 只有一条\n")
        assert store.read_notes() == "# 重写\n\n- 只有一条\n"

        store.clear_history()
        assert store.load_messages() == []
        assert store.read_notes() != ""   # 清历史不影响长期记忆

    # ---- 3. 记忆工具 remember / recall ----
    with tempfile.TemporaryDirectory() as tmp:
        store = MemoryStore(tmp)
        tools = {t.name: t for t in make_memory_tools(store)}

        params = tools["remember"].validate({"note": "我下周要去合肥出差"})
        result = await tools["remember"].execute("call1", params)
        assert not result.is_error and "合肥" in result.content
        assert "我下周要去合肥出差" in store.read_notes()

        params = tools["recall"].validate({"query": "合肥"})
        result = await tools["recall"].execute("call2", params)
        assert "合肥" in result.content

        params = tools["recall"].validate({"query": "不存在的关键词"})
        result = await tools["recall"].execute("call3", params)
        assert "没有找到" in result.content

    # ---- 4. Agent 集成：对话记忆跨实例恢复 ----
    with tempfile.TemporaryDirectory() as tmp:
        p1 = ScriptedProvider([LLMResponse(content="你好小明", finish_reason="stop")])
        agent1 = Agent(p1, system_prompt="测试助手", memory=tmp)
        await agent1.prompt("我叫小明")

        # 重启：新 Agent（新的 provider）指向同一记忆目录
        p2 = ScriptedProvider([LLMResponse(content="你叫小明", finish_reason="stop")])
        agent2 = Agent(p2, system_prompt="测试助手", memory=tmp)
        assert any(m.content == "我叫小明" for m in agent2.messages), "应恢复之前的历史"
        assert any(m.content == "你好小明" for m in agent2.messages)

        await agent2.prompt("我叫什么？")
        sent = p2.received[0]
        sent_texts = [m.get("content") or "" for m in sent]
        assert "我叫小明" in sent_texts and "我叫什么？" in sent_texts, (
            f"第二次请求应带上历史消息: {sent_texts}"
        )

        # 历史只追加不重复：用户消息共 2 条、assistant 2 条
        saved = MemoryStore(tmp).load_messages()
        assert sum(1 for m in saved if m.role == Role.USER) == 2
        assert sum(1 for m in saved if m.role == Role.ASSISTANT) == 2

    # ---- 5. Agent + 记忆工具：模型调用 remember 后写入长期记忆 ----
    with tempfile.TemporaryDirectory() as tmp:
        store = MemoryStore(tmp)
        provider = ScriptedProvider([
            LLMResponse(
                content=None,
                tool_calls=[ToolCallRequest(id="m1", name="remember",
                                            arguments={"note": "用户偏好简洁回答"})],
                finish_reason="tool_calls",
            ),
            LLMResponse(content="好的，记住了。", finish_reason="stop"),
        ])
        agent = Agent(provider, tools=make_memory_tools(store), system_prompt="测试")
        await agent.prompt("记住：我喜欢简洁回答")
        assert "用户偏好简洁回答" in store.read_notes()
        assert agent.final_answer == "好的，记住了。"

    print("[OK] 记忆机制测试通过：序列化 / 对话记忆 / 长期记忆 / 记忆工具 / 跨实例恢复")


if __name__ == "__main__":
    asyncio.run(main())
