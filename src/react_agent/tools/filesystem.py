"""文件工具：read / write / edit。

三个工具能力正交：
- ``read``  ：读文件（支持 offset/limit 分段读大文件）
- ``write`` ：新建或整体覆盖文件
- ``edit``  ：对已有文件做精确的局部替换（old_text → new_text）

安全边界：所有路径都限制在工作目录内，拒绝 ``../`` 越界访问。
"""
from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from react_agent.agent.tools import Tool, ToolResult

# 工作目录：所有文件操作都限制在这个目录内
WORKDIR = Path.cwd()

# 单次读取的最大行数（防止大文件撑爆上下文）
_MAX_READ_LINES = 2000


def _resolve(path: str) -> Path:
    """把相对路径解析到工作目录内，并阻止路径越界。

    模型给的路径不可信，可能传 ``../../etc/passwd`` 试图逃出工作目录。
    这里统一解析成绝对路径后检查前缀，越界直接报错。
    """
    workdir = WORKDIR.resolve()
    resolved = (workdir / path).resolve()
    if not str(resolved).startswith(str(workdir)):
        raise ValueError(f"路径越界，拒绝访问: {path}")
    return resolved


# ==================== read ====================


class ReadParams(BaseModel):
    """read 工具的参数。"""

    path: str = Field(description="要读取的文件路径（相对工作目录）")
    offset: int | None = Field(default=None, description="从第几行开始读（从 1 开始计数）")
    limit: int | None = Field(default=None, description="最多读多少行")


async def _read(tool_call_id: str, params: ReadParams, on_update=None) -> ToolResult:
    """读取文本文件，可选按行截取。"""
    try:
        path = _resolve(params.path)
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        return ToolResult.error(f"读取失败: {exc}")

    lines = text.splitlines()

    # 处理 offset / limit（offset 从 1 开始，符合人类习惯）
    start = max(0, (params.offset or 1) - 1)
    count = params.limit or _MAX_READ_LINES
    selected = lines[start:start + count]

    # 内容被截断时，明确告诉模型「还有更多」，方便它继续用 offset 读
    truncated = start + len(selected) < len(lines)
    body = "\n".join(selected)
    if truncated:
        body += f"\n\n[输出被截断：共 {len(lines)} 行，已显示第 {start + 1}-{start + len(selected)} 行]"

    return ToolResult(
        content=body,
        structured_content=text,
        details={"path": str(path), "total_lines": len(lines), "truncated": truncated},
    )


read = Tool(
    name="read",
    description="读取一个文本文件的内容。大文件可用 offset/limit 分段读取。",
    parameters=ReadParams,
    execute=_read,
    execution_mode="parallel",
)


# ==================== write ====================


class WriteParams(BaseModel):
    """write 工具的参数。"""

    path: str = Field(description="要写入的文件路径（相对工作目录）")
    content: str = Field(description="要写入的完整内容")


async def _write(tool_call_id: str, params: WriteParams, on_update=None) -> ToolResult:
    """新建或整体覆盖文件；父目录不存在时自动创建。"""
    try:
        path = _resolve(params.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        existed = path.exists()
        path.write_text(params.content, encoding="utf-8")
    except Exception as exc:
        return ToolResult.error(f"写入失败: {exc}")

    action = "覆盖" if existed else "创建"
    return ToolResult(
        content=f"已{action}文件 {params.path}（{len(params.content)} 字符）",
        structured_content={"path": str(path), "bytes": len(params.content.encode('utf-8'))},
        details={"path": str(path), "overwrote": existed},
    )


write = Tool(
    name="write",
    description="新建或整体覆盖一个文件；父目录会自动创建。只适合新文件或整篇重写。",
    parameters=WriteParams,
    execute=_write,
    execution_mode="sequential",   # 写操作串行执行，避免并发写冲突
)


# ==================== edit ====================


class EditItem(BaseModel):
    """一处替换：把 old_text 换成 new_text。"""

    old_text: str = Field(description="要被替换的原文，必须在文件中唯一出现")
    new_text: str = Field(description="替换成的新文本")


class EditParams(BaseModel):
    """edit 工具的参数。"""

    path: str = Field(description="要修改的文件路径（相对工作目录）")
    edits: list[EditItem] = Field(description="一处或多处精确替换")


async def _edit(tool_call_id: str, params: EditParams, on_update=None) -> ToolResult:
    """对文件做精确替换。

    规则（很重要，否则容易改错地方）：
    1. 每个 ``old_text`` 必须在原文件中**恰好出现一次**——出现 0 次说明写错了，
       出现多次说明不唯一、无法确定改哪处，两种情况都拒绝执行。
    2. 多处替换互不重叠，全部基于「原始内容」匹配。
    """
    try:
        path = _resolve(params.path)
        original = path.read_text(encoding="utf-8")
    except Exception as exc:
        return ToolResult.error(f"读取失败: {exc}")

    # 先整体校验：任何一处不合法就整体放弃，避免改了一半留下半成品
    for item in params.edits:
        occurrences = original.count(item.old_text)
        if occurrences == 0:
            return ToolResult.error(f"未找到要替换的文本（old_text）：{item.old_text[:80]!r}")
        if occurrences > 1:
            return ToolResult.error(
                f"要替换的文本出现了 {occurrences} 次，不唯一，请提供更长的上下文：{item.old_text[:80]!r}"
            )

    # 校验通过后逐处替换
    updated = original
    for item in params.edits:
        updated = updated.replace(item.old_text, item.new_text, 1)

    try:
        path.write_text(updated, encoding="utf-8")
    except Exception as exc:
        return ToolResult.error(f"写入失败: {exc}")

    return ToolResult(
        content=f"已修改文件 {params.path}（{len(params.edits)} 处替换）",
        structured_content={"path": str(path), "edits": len(params.edits)},
        details={"path": str(path), "count": len(params.edits)},
    )


edit = Tool(
    name="edit",
    description="对文件做精确的局部替换。每处 old_text 必须在文件中唯一出现。大改动用 write 整篇重写。",
    parameters=EditParams,
    execute=_edit,
    execution_mode="sequential",
)
