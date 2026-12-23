"""工具层测试（不花 API）：文件工具（read/write/edit）、shell 工具、工具注册表。

运行：
    .venv/Scripts/python.exe tests/test_tools.py
"""
from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

from pydantic import BaseModel

from react_agent.agent.tools import Tool, ToolRegistry, ToolResult
from react_agent.tools import edit, read, write
from react_agent.tools import filesystem as fs
from react_agent.tools import shell as sh


async def _run(tool, arguments: dict) -> ToolResult:
    params = tool.validate(arguments)
    return await tool.execute("test-call", params)


async def main() -> None:
    # ==================== 文件工具（在临时工作目录内测试）====================
    original_workdir = fs.WORKDIR
    with tempfile.TemporaryDirectory() as tmp:
        fs.WORKDIR = Path(tmp)
        try:
            # ---- write：自动创建父目录；新建 / 覆盖 ----
            res = await _run(write, {"path": "sub/a.txt", "content": "hello world\nline2\nline3"})
            assert not res.is_error and "创建" in res.content
            assert (Path(tmp) / "sub" / "a.txt").read_text(encoding="utf-8").startswith("hello world")
            res = await _run(write, {"path": "sub/a.txt", "content": "hello world\nline2\nline3"})
            assert "覆盖" in res.content

            # ---- read：整文件 / offset+limit / 截断提示 ----
            res = await _run(read, {"path": "sub/a.txt"})
            assert not res.is_error
            assert res.content == "hello world\nline2\nline3"
            assert res.structured_content == "hello world\nline2\nline3"
            res = await _run(read, {"path": "sub/a.txt", "offset": 2, "limit": 1})
            assert res.content.startswith("line2")
            assert "输出被截断" in res.content and "共 3 行" in res.content
            assert res.details["total_lines"] == 3 and res.details["truncated"] is True

            # 读取不存在的文件 → 错误结果
            res = await _run(read, {"path": "no_such_file.txt"})
            assert res.is_error and "读取失败" in res.content

            # ---- edit：精确替换 / 多处替换 ----
            res = await _run(edit, {"path": "sub/a.txt", "edits": [
                {"old_text": "hello", "new_text": "HELLO"},
                {"old_text": "line3", "new_text": "LINE3"},
            ]})
            assert not res.is_error
            content = (Path(tmp) / "sub" / "a.txt").read_text(encoding="utf-8")
            assert content == "HELLO world\nline2\nLINE3"

            # old_text 不存在 → 报错且不改文件
            res = await _run(edit, {"path": "sub/a.txt", "edits": [
                {"old_text": "not-exist", "new_text": "x"},
            ]})
            assert res.is_error and "未找到" in res.content
            assert (Path(tmp) / "sub" / "a.txt").read_text(encoding="utf-8") == content

            # old_text 不唯一 → 报错
            (Path(tmp) / "dup.txt").write_text("ab ab", encoding="utf-8")
            res = await _run(edit, {"path": "dup.txt", "edits": [
                {"old_text": "ab", "new_text": "x"},
            ]})
            assert res.is_error and "不唯一" in res.content

            # 多处编辑中有一处非法 → 整体放弃（原子性）
            res = await _run(edit, {"path": "sub/a.txt", "edits": [
                {"old_text": "HELLO", "new_text": "X"},
                {"old_text": "not-exist", "new_text": "Y"},
            ]})
            assert res.is_error
            assert (Path(tmp) / "sub" / "a.txt").read_text(encoding="utf-8") == content

            # ---- 路径越界保护 ----
            res = await _run(write, {"path": "../evil.txt", "content": "x"})
            assert res.is_error and "路径越界" in res.content
            res = await _run(read, {"path": "../evil.txt"})
            assert res.is_error and "路径越界" in res.content
        finally:
            fs.WORKDIR = original_workdir

    # ==================== shell 工具 ====================
    # _decode_output 编码兼容
    assert sh._decode_output(b"") == ""
    assert sh._decode_output("hello".encode("utf-8")) == "hello"
    assert sh._decode_output("中文输出".encode("gbk")) == "中文输出"
    utf16_text = "wsl: 中文输出"
    assert sh._decode_output(utf16_text.encode("utf-16-le")) == utf16_text

    # echo 命令：正常返回 + 退出码 0
    res = await _run(sh.bash, {"command": "echo hello-react-agent"})
    assert not res.is_error
    assert "hello-react-agent" in res.content and "[退出码: 0]" in res.content
    assert res.structured_content["exit_code"] == 0

    # 非零退出码 → is_error=True，仍返回输出与退出码
    res = await _run(sh.bash, {"command": "exit 3"})
    assert res.is_error and "[退出码: 3]" in res.content
    assert res.structured_content["exit_code"] == 3

    # 超时保护
    res = await _run(sh.bash, {"command": "sleep 5", "timeout": 1})
    assert res.is_error and "超时" in res.content

    # 超长输出截断
    res = await _run(sh.bash, {"command": "yes x | head -c 25000"})
    assert not res.is_error
    assert "输出被截断" in res.content

    # ==================== 工具注册表 / 参数校验 ====================
    registry = ToolRegistry()
    assert registry.register(read) is read
    assert registry.get("read") is read
    assert registry.all() == [read]
    schema = registry.openai_schemas()[0]
    assert schema["type"] == "function" and schema["function"]["name"] == "read"
    try:
        registry.register(read)
        raise AssertionError("重复注册应报错")
    except ValueError:
        pass

    # 模型有时把参数传成 JSON 字符串，也能解析
    params = read.validate('{"path": "a.txt", "limit": 2}')
    assert params.path == "a.txt" and params.limit == 2
    # 空参数 / 缺少必填字段 → 校验失败（抛异常）
    try:
        read.validate("")
        raise AssertionError("缺少必填 path 应校验失败")
    except Exception:
        pass

    print("[OK] 工具层测试通过：文件工具 / 路径保护 / shell / 注册表 / 参数校验")


if __name__ == "__main__":
    asyncio.run(main())
