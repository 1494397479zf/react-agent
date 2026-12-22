"""记忆机制：对话记忆（跨重启保留历史）+ 长期记忆（跨会话保留要点）。

轻量版实现，包含两样东西：

1. **对话记忆** ``session.jsonl``
   把消息历史逐条追加写入 JSONL 文件；新建 Agent 时读回，实现「重启后接着聊」。

2. **长期记忆** ``MEMORY.md``
   一个 Markdown 文件，保存需要跨会话记住的要点（用户偏好、待办等），
   由 ``remember`` / ``recall`` 工具读写；也支持程序直接读写。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .messages import Message, Role
from ..llm.types import ToolCallRequest, Usage


# ==================== Message <-> dict 序列化 ====================


def message_to_dict(message: Message) -> dict[str, Any]:
    """把 Message 转成可 JSON 序列化的字典。"""
    data: dict[str, Any] = {
        "role": message.role.value,
        "content": message.content,
        "timestamp": message.timestamp,
    }
    if message.tool_calls:
        data["tool_calls"] = [
            {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
            for tc in message.tool_calls
        ]
    if message.reasoning_content is not None:
        data["reasoning_content"] = message.reasoning_content
    if message.stop_reason is not None:
        data["stop_reason"] = message.stop_reason
    if message.usage is not None:
        data["usage"] = {
            "input_tokens": message.usage.input_tokens,
            "output_tokens": message.usage.output_tokens,
            "total_tokens": message.usage.total_tokens,
            "cache_read_tokens": message.usage.cache_read_tokens,
        }
    if message.tool_call_id is not None:
        data["tool_call_id"] = message.tool_call_id
    if message.tool_name is not None:
        data["tool_name"] = message.tool_name
    if message.is_error:
        data["is_error"] = True
    return data


def dict_to_message(data: dict[str, Any]) -> Message:
    """把字典还原成 Message（message_to_dict 的逆操作）。"""
    tool_calls = None
    if data.get("tool_calls"):
        tool_calls = [
            ToolCallRequest(id=tc["id"], name=tc["name"], arguments=tc.get("arguments"))
            for tc in data["tool_calls"]
        ]

    usage = None
    if data.get("usage"):
        u = data["usage"]
        usage = Usage(
            input_tokens=u.get("input_tokens", 0),
            output_tokens=u.get("output_tokens", 0),
            total_tokens=u.get("total_tokens"),
            cache_read_tokens=u.get("cache_read_tokens"),
        )

    return Message(
        role=Role(data["role"]),
        content=data.get("content"),
        tool_calls=tool_calls,
        reasoning_content=data.get("reasoning_content"),
        stop_reason=data.get("stop_reason"),
        usage=usage,
        tool_call_id=data.get("tool_call_id"),
        tool_name=data.get("tool_name"),
        is_error=bool(data.get("is_error", False)),
        timestamp=data.get("timestamp", 0.0),
    )


# ==================== MemoryStore ====================


class MemoryStore:
    """记忆存储：目录下两个文件——session.jsonl（对话）与 MEMORY.md（长期记忆）。"""

    def __init__(self, directory: str | Path = ".memory") -> None:
        self.directory = Path(directory)
        self.history_path = self.directory / "session.jsonl"
        self.notes_path = self.directory / "MEMORY.md"

    # ---------- 对话记忆 ----------

    def append_messages(self, messages: list[Message]) -> None:
        """把一批新消息追加写入 JSONL 文件（只追加，不改旧记录）。"""
        if not messages:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        with self.history_path.open("a", encoding="utf-8") as f:
            for message in messages:
                f.write(json.dumps(message_to_dict(message), ensure_ascii=False) + "\n")

    def load_messages(self) -> list[Message]:
        """读回全部历史消息；文件不存在返回空列表。"""
        if not self.history_path.exists():
            return []
        messages: list[Message] = []
        for line in self.history_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                messages.append(dict_to_message(json.loads(line)))
            except Exception:
                # 跳过损坏的行，不让一行坏数据拖垮整个历史
                continue
        return messages

    def clear_history(self) -> None:
        """清空对话记忆（保留长期记忆）。"""
        if self.history_path.exists():
            self.history_path.unlink()

    # ---------- 长期记忆 ----------

    def read_notes(self) -> str:
        """读取长期记忆全文；不存在返回空字符串。"""
        if not self.notes_path.exists():
            return ""
        return self.notes_path.read_text(encoding="utf-8")

    def write_notes(self, content: str) -> None:
        """整体覆盖写长期记忆。"""
        self.directory.mkdir(parents=True, exist_ok=True)
        self.notes_path.write_text(content, encoding="utf-8")

    def add_note(self, note: str) -> None:
        """追加一条长期记忆（以 Markdown 列表项保存）。"""
        note = note.strip()
        if not note:
            return
        existing = self.read_notes().rstrip()
        line = f"- {note}"
        if existing:
            content = existing + "\n" + line + "\n"
        else:
            content = "# 长期记忆\n\n" + line + "\n"
        self.write_notes(content)
