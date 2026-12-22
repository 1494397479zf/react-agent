"""记忆工具：remember（写入长期记忆）与 recall（读取长期记忆）。

长期记忆保存在 MemoryStore 的 MEMORY.md 里，跨会话、跨重启保留。
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from react_agent.agent.memory import MemoryStore
from react_agent.agent.tools import Tool, ToolResult


class RememberParams(BaseModel):
    """remember 工具的参数。"""

    note: str = Field(description="要长期记住的信息（一句话要点）")


class RecallParams(BaseModel):
    """recall 工具的参数。"""

    query: str | None = Field(default=None, description="可选关键词，用来筛选记忆")


def make_memory_tools(store: MemoryStore) -> list[Tool]:
    """创建绑定到某个 MemoryStore 的记忆工具（remember / recall）。"""

    async def _remember(tool_call_id: str, params: RememberParams, on_update=None) -> ToolResult:
        try:
            store.add_note(params.note)
        except Exception as exc:
            return ToolResult.error(f"保存记忆失败: {exc}")
        return ToolResult(
            content=f"已记住：{params.note}",
            structured_content={"note": params.note},
        )

    async def _recall(tool_call_id: str, params: RecallParams, on_update=None) -> ToolResult:
        text = store.read_notes().strip()
        if not text:
            return ToolResult(content="暂无长期记忆。", structured_content=[])

        if params.query:
            keyword = params.query.lower()
            lines = [
                line for line in text.splitlines()
                if keyword in line.lower() and not line.startswith("#")
            ]
            if not lines:
                return ToolResult(content=f"没有找到与「{params.query}」相关的记忆。",
                                  structured_content=[])
            return ToolResult(content="\n".join(lines), structured_content=lines)

        return ToolResult(content=text, structured_content=text)

    remember = Tool(
        name="remember",
        description="把重要信息（用户偏好、待办事项等）写入长期记忆，跨会话保留。",
        parameters=RememberParams,
        execute=_remember,
        execution_mode="sequential",   # 写文件，串行执行避免并发写冲突
    )
    recall = Tool(
        name="recall",
        description="读取长期记忆里保存的信息；可以传入关键词筛选。",
        parameters=RecallParams,
        execute=_recall,
    )
    return [remember, recall]
