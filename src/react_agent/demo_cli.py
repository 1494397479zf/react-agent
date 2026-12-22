"""统一演示 CLI：一条命令列出 / 运行所有演示，方便汇报展示。

用法（项目根目录）：
    python -m react_agent demo list          # 列出所有演示
    python -m react_agent demo run agent     # 运行指定演示
    python -m react_agent demo run weather 上海
    python -m react_agent demo run review
    python -m react_agent demo tests         # 一键跑全部测试（不花 API）

也可以省略 run：python -m react_agent demo checkpoint
"""
from __future__ import annotations

import asyncio
import importlib.util
import inspect
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# 项目根目录（src/react_agent/demo_cli.py 向上两级）
ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = ROOT / "examples"
TESTS_DIR = ROOT / "tests"


@dataclass(frozen=True)
class DemoSpec:
    name: str
    title: str
    description: str
    needs_api: bool = True


# 演示清单（按展示顺序）
DEMOS: list[DemoSpec] = [
    DemoSpec("chat", "交互式对话", "多轮问答式 Agent：工具 + 记忆 + 上下文管理（REPL）"),
    DemoSpec("agent", "通用 Agent 多步任务", "读取文件 → 写文件 → bash 查看（可传任务文本）"),
    DemoSpec("weather", "查天气", "查询明天天气并给出出行建议（可传城市，默认北京）"),
    DemoSpec("workflow", "Workflow 编排（基础）", "读文件 → 模型总结，node + action 链式编排"),
    DemoSpec("workflow-agent", "Workflow 编排（AgentNode）", "Agent 写文件 → 校验分支 → 模型总结"),
    DemoSpec("review", "Workflow 审核-修订循环", "草稿 → 审核 → 不通过带反馈重写（最多3次）→ 保存 → 总结"),
    DemoSpec("parallel", "Workflow 并行", "并行查询多城市天气 → 模型汇总"),
    DemoSpec("context", "上下文摘要压缩", "小窗口触发摘要压缩：旧消息 → [历史摘要]"),
    DemoSpec("memory-remember", "记忆演示 1/2：写入", "模型调用 remember 写入长期记忆"),
    DemoSpec("memory-ask", "记忆演示 2/2：回忆", "新进程加载历史 + recall 读取长期记忆后回答"),
    DemoSpec("memory-clear", "清空演示记忆", "删除 .memory/demo 目录（不调用 API）", needs_api=False),
    DemoSpec("checkpoint", "断点续跑", "n2 失败后 resume 从断点继续，已成功节点不重跑", needs_api=False),
    DemoSpec("goal", "目标驱动 Hook（GoalHook）", "围绕目标持续运行，goal_complete / 检查器判定完成后结束"),
]
DEMO_BY_NAME: dict[str, DemoSpec] = {d.name: d for d in DEMOS}


def _load_example(filename: str):
    """按文件路径加载 examples 下的演示模块。"""
    path = EXAMPLES_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"找不到示例文件: {path}（请在项目根目录运行）")
    module_name = f"react_agent_example_{path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


async def _run_example_main(filename: str) -> None:
    """加载 examples 里的模块并调用它的 main()（同步/异步都支持）。"""
    module = _load_example(filename)
    result = module.main()
    if inspect.isawaitable(result):
        await result


async def _dispatch(name: str, args: list[str]) -> None:
    """分发到对应的演示实现。"""
    if name == "chat":
        from .chat import run_chat
        await run_chat()
    elif name == "agent":
        from .cli import run
        prompt = " ".join(args) or (
            "读取 purpose.md 的内容；"
            "然后在 notes 目录下创建 hello.txt，把 purpose.md 的内容写进去；"
            "最后用 bash 查看 notes 目录下的文件。"
        )
        await run(prompt)
    elif name == "weather":
        from .cli import run
        city = args[0] if args else "北京"
        await run(f"帮我查一下{city}明天的天气，并给出出行建议")
    elif name == "workflow":
        await _run_example_main("workflow_demo.py")
    elif name == "workflow-agent":
        await _run_example_main("workflow_agent_demo.py")
    elif name == "review":
        await _run_example_main("workflow_review_demo.py")
    elif name == "parallel":
        await _run_example_main("parallel_demo.py")
    elif name == "context":
        await _run_example_main("context_demo.py")
    elif name == "checkpoint":
        await _run_example_main("checkpoint_demo.py")
    elif name == "goal":
        await _run_example_main("goal_demo.py")
    elif name == "memory-remember":
        module = _load_example("memory_demo.py")
        await module.run(module.REMEMBER_TASK)
    elif name == "memory-ask":
        module = _load_example("memory_demo.py")
        await module.run(module.ASK_TASK)
    elif name == "memory-clear":
        memory_dir = ROOT / ".memory" / "demo"
        if memory_dir.exists():
            shutil.rmtree(memory_dir)
        print(f"已清空演示记忆目录: {memory_dir}")
    else:
        raise ValueError(f"未知演示: {name}")


def _print_list() -> None:
    """打印所有可用演示。"""
    print("可用演示（用法: python -m react_agent demo run <名称> [参数]）\n")
    for d in DEMOS:
        tag = "需要 API" if d.needs_api else "无需 API"
        print(f"  {d.name:<16} [{tag}] {d.title}")
        print(f"  {'':<16}        {d.description}")
    print(f"  {'tests':<16} [无需 API] 运行全部自动测试")
    print("\n示例:")
    print("  python -m react_agent demo run weather 上海")
    print("  python -m react_agent demo tests")


def _run_tests() -> None:
    """运行 tests/ 下全部 test_*.py（不花 API）。"""
    test_files = sorted(TESTS_DIR.glob("test_*.py"))
    if not test_files:
        print("没有找到测试文件")
        return
    passed = failed = 0
    for path in test_files:
        result = subprocess.run(
            [sys.executable, str(path)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        ok = result.returncode == 0
        print(f"  {'✓' if ok else '✗'} {path.name}")
        if ok:
            passed += 1
        else:
            failed += 1
            print("    输出:", (result.stdout + result.stderr).strip().splitlines()[-3:])
    print(f"\n测试结果: {passed} 通过, {failed} 失败")
    if failed:
        sys.exit(1)


def main(argv: list[str] | None = None) -> None:
    """入口：解析参数并运行对应演示。"""
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    load_dotenv()

    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("list", "-h", "--help", "help"):
        _print_list()
        return
    if argv[0] == "tests":
        _run_tests()
        return

    # 支持两种写法：demo run <name> 或 demo <name>
    if argv[0] == "run":
        if len(argv) < 2:
            _print_list()
            return
        name, args = argv[1], argv[2:]
    else:
        name, args = argv[0], argv[1:]

    spec = DEMO_BY_NAME.get(name)
    if spec is None:
        print(f"未知演示: {name!r}\n")
        _print_list()
        return

    if spec.needs_api and not os.environ.get("DEEPSEEK_API_KEY"):
        print("⚠️  请先设置 DEEPSEEK_API_KEY（复制 .env.example 为 .env 并填入）")
        return

    print(f"\n▶ 演示: {spec.title}")
    print("=" * 60)
    asyncio.run(_dispatch(name, args))


if __name__ == "__main__":
    main()
