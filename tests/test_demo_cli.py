"""统一演示 CLI 测试（不花 API）：列表、未知演示、示例加载、memory-clear 分发。

运行：
    .venv/Scripts/python.exe tests/test_demo_cli.py
"""
from __future__ import annotations

import asyncio
import io
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

from react_agent import demo_cli


def main() -> None:
    # ---- 1. list：所有演示名都在 ----
    buf = io.StringIO()
    with redirect_stdout(buf):
        demo_cli.main(["list"])
    out = buf.getvalue()
    for name in ("chat", "agent", "weather", "workflow", "workflow-agent", "review",
                 "parallel", "context", "memory-remember", "memory-ask",
                 "memory-clear", "checkpoint", "goal", "tests"):
        assert name in out, f"演示列表中缺少 {name}"
    assert "可用演示" in out

    # ---- 2. 未知演示：提示 + 打印列表，不崩溃 ----
    buf = io.StringIO()
    with redirect_stdout(buf):
        demo_cli.main(["not-a-demo"])
    out = buf.getvalue()
    assert "未知演示" in out and "可用演示" in out

    # ---- 3. 示例模块可以按路径加载 ----
    module = demo_cli._load_example("checkpoint_demo.py")
    assert callable(getattr(module, "main", None))
    try:
        demo_cli._load_example("no_such_example.py")
        raise AssertionError("不存在的示例应报错")
    except FileNotFoundError:
        pass

    # ---- 4. memory-clear 分发：清空演示记忆目录（用临时 ROOT，不碰真实目录）----
    original_root = demo_cli.ROOT
    with tempfile.TemporaryDirectory() as tmp:
        demo_cli.ROOT = Path(tmp)
        demo_dir = Path(tmp) / ".memory" / "demo"
        demo_dir.mkdir(parents=True)
        buf = io.StringIO()
        with redirect_stdout(buf):
            asyncio.run(demo_cli._dispatch("memory-clear", []))
        assert not demo_dir.exists()
        assert "已清空" in buf.getvalue()
    demo_cli.ROOT = original_root

    print("[OK] 演示 CLI 测试通过：列表 / 未知演示 / 示例加载 / memory-clear")


if __name__ == "__main__":
    main()
