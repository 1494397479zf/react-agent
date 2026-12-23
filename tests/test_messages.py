"""消息模型测试（不花 API）：Message.to_llm_message 各角色转换。

运行：
    .venv/Scripts/python.exe tests/test_messages.py
"""
from __future__ import annotations

import asyncio

from react_agent.agent.messages import Message, Role
from react_agent.llm.types import ToolCallRequest


async def main() -> None:
    # system / user
    assert Message.system("sys").to_llm_message() == {"role": "system", "content": "sys"}
    assert Message.user("hi").to_llm_message() == {"role": "user", "content": "hi"}

    # assistant（纯文本）
    simple = Message(role=Role.ASSISTANT, content="答案")
    assert simple.to_llm_message() == {"role": "assistant", "content": "答案"}

    # assistant（工具调用）：content 强制为 None，tool_calls 转成 OpenAI 格式
    tc_msg = Message(
        role=Role.ASSISTANT, content="不应保留",
        reasoning_content="思考",
        tool_calls=[ToolCallRequest(id="c1", name="read", arguments={"path": "a.txt"})],
    )
    llm = tc_msg.to_llm_message()
    assert llm["role"] == "assistant" and llm["content"] is None
    assert llm["tool_calls"][0]["id"] == "c1"
    assert llm["tool_calls"][0]["function"]["name"] == "read"
    assert '"path"' in llm["tool_calls"][0]["function"]["arguments"]
    assert llm["reasoning_content"] == "思考"

    # 没有 reasoning_content 时不额外带该字段
    plain = Message(role=Role.ASSISTANT, content="x").to_llm_message()
    assert "reasoning_content" not in plain

    # tool 消息：必须带 tool_call_id
    tool_msg = Message.tool("结果内容", "c1", "read", is_error=True)
    tool_llm = tool_msg.to_llm_message()
    assert tool_llm == {"role": "tool", "tool_call_id": "c1", "content": "结果内容"}
    assert tool_msg.is_error is True and tool_msg.tool_name == "read"

    print("[OK] 消息模型测试通过：to_llm_message 各角色转换正确")


if __name__ == "__main__":
    asyncio.run(main())
