"""shell 工具：执行 shell 命令。

这是四个基础能力里最通用的一个——有了它，列目录、搜索文件、运行脚本
都可以用命令行完成，不必为每种操作单独造工具。

执行方式：优先用 ``bash -c``（Git Bash / WSL 都提供），没有 bash 时退回
系统默认 shell。输出（stdout + stderr 合并）会截断，避免撑爆上下文。
"""
from __future__ import annotations

import asyncio
import shutil
from typing import Any

from pydantic import BaseModel, Field

from react_agent.agent.tools import Tool, ToolResult

# 单次输出最多返回多少字符
_MAX_OUTPUT_CHARS = 20_000
# 默认/最大超时（秒）
_DEFAULT_TIMEOUT = 120
_MAX_TIMEOUT = 600


class BashParams(BaseModel):
    """bash 工具的参数。"""

    command: str = Field(description="要执行的 shell 命令")
    timeout: int | None = Field(default=None, description="超时秒数，默认 120，最大 600")


async def _run_command(command: str, timeout: int) -> dict[str, Any]:
    """执行命令并收集输出。优先 bash，其次系统默认 shell。"""
    bash = shutil.which("bash")
    if bash:
        process = await asyncio.create_subprocess_exec(
            bash, "-c", command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,   # 合并 stderr 到 stdout，简化输出
        )
    else:
        process = await asyncio.create_subprocess_shell(
            command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )

    try:
        stdout, _ = await asyncio.wait_for(process.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        process.kill()
        await process.wait()
        raise TimeoutError(f"命令超时（超过 {timeout} 秒）")

    # 编码兼容：先试 UTF-8，失败再试 GBK（Windows 中文控制台常用 GBK）
    for encoding in ("utf-8", "gbk"):
        try:
            output = stdout.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        output = stdout.decode("utf-8", errors="replace")

    return {"output": output, "exit_code": process.returncode or 0}


async def _bash(tool_call_id: str, params: BashParams, on_update=None) -> ToolResult:
    """执行 shell 命令。退出码非 0 视为错误结果（模型仍能看到输出）。"""
    timeout = min(params.timeout or _DEFAULT_TIMEOUT, _MAX_TIMEOUT)

    try:
        result = await _run_command(params.command, timeout)
    except Exception as exc:
        return ToolResult.error(f"执行失败: {exc}")

    output = result["output"].strip()
    if len(output) > _MAX_OUTPUT_CHARS:
        output = output[:_MAX_OUTPUT_CHARS] + f"\n\n[输出被截断，共 {len(output)} 字符]"

    exit_code = result["exit_code"]
    content = f"{output}\n\n[退出码: {exit_code}]" if output else f"[退出码: {exit_code}]"

    return ToolResult(
        content=content,
        structured_content={"output": output, "exit_code": exit_code},
        details={"command": params.command, "exit_code": exit_code},
        is_error=exit_code != 0,
    )


bash = Tool(
    name="bash",
    description="执行 shell 命令（列出目录、搜索文件、运行脚本等），返回合并后的输出与退出码。",
    parameters=BashParams,
    execute=_bash,
    execution_mode="sequential",   # 命令串行执行，避免并发互相干扰
)
