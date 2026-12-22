"""内置 Hook 预设：围绕 ReAct 循环的三种 hook 点实现常用能力。

三种 hook 点（见 hooks.py / loop.py）：
- ``before_tool_call`` ：工具执行前 → 可拦截（返回 BeforeToolCallResult(block=True)）
- ``after_tool_call``  ：工具执行后 → 可改写结果
- ``finish_turn``      ：一轮结束后 → 返回 "continue" / "end" 控制循环是否继续

本模块提供：
- ``GoalHook``              ：目标驱动 + 完成判定（goal_complete 工具 / 自定义 checker）
- ``DangerousCommandGuard`` ：拦截危险 bash 命令
- ``ToolCallLimitHook``     ：限制总工具调用次数
- ``TruncateToolOutputHook``：截断过长的工具输出（保护上下文）
- ``StatsHook``             ：统计轮次 / 工具调用次数 / 错误数
- ``chain_before`` / ``chain_after`` / ``chain_finish_turn``：组合多个 hook
"""
from __future__ import annotations

import inspect
import re
from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel, Field

from .hooks import (
    AfterToolCallContext,
    AfterToolCallResult,
    BeforeToolCallContext,
    BeforeToolCallResult,
    TurnContext,
)
from .messages import Message
from .tools import Tool, ToolResult


# ==================== 组合工具 ====================


async def _maybe_await(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


def chain_before(*hooks: Callable | None) -> Callable:
    """把多个 before_tool_call hook 串起来：任意一个 block 就返回该结果。"""
    async def _before(ctx: BeforeToolCallContext) -> BeforeToolCallResult | None:
        for hook in hooks:
            if hook is None:
                continue
            result = await _maybe_await(hook(ctx))
            if result is not None and getattr(result, "block", False):
                return result
        return None
    return _before


def chain_after(*hooks: Callable | None) -> Callable:
    """把多个 after_tool_call hook 串起来：依次执行，后面的 hook 看到前面改写后的结果。"""
    async def _after(ctx: AfterToolCallContext) -> AfterToolCallResult | None:
        result = ctx.result
        is_error = ctx.is_error
        last_content: str | None = None
        last_is_error: bool | None = None
        last_terminate: bool | None = None

        for hook in hooks:
            if hook is None:
                continue
            sub_ctx = AfterToolCallContext(
                message=ctx.message, tool_call_id=ctx.tool_call_id, tool_name=ctx.tool_name,
                args=ctx.args, result=result, is_error=is_error,
            )
            hook_result = await _maybe_await(hook(sub_ctx))
            if hook_result is None:
                continue
            if hook_result.content is not None:
                result.content = hook_result.content
                last_content = hook_result.content
            if hook_result.is_error is not None:
                result.is_error = hook_result.is_error
                is_error = hook_result.is_error
                last_is_error = hook_result.is_error
            if hook_result.terminate is not None:
                result.terminate = hook_result.terminate
                last_terminate = hook_result.terminate

        if last_content is None and last_is_error is None and last_terminate is None:
            return None
        return AfterToolCallResult(content=last_content, is_error=last_is_error, terminate=last_terminate)
    return _after


def chain_finish_turn(*hooks: Callable | None) -> Callable:
    """把多个 finish_turn hook 串起来：任意一个返回 "end" 就结束；否则有 "continue" 就继续。"""
    async def _finish(ctx: TurnContext) -> str | None:
        decisions = []
        for hook in hooks:
            if hook is None:
                continue
            decision = await _maybe_await(hook(ctx))
            if decision is not None:
                decisions.append(decision)
        if "end" in decisions:
            return "end"
        if "continue" in decisions:
            return "continue"
        return None
    return _finish


# ==================== GoalHook：目标驱动 + 完成判定 ====================


class GoalCompleteParams(BaseModel):
    """goal_complete 工具的参数。"""

    summary: str = Field(description="简要说明目标是如何完成的 / 达成了什么")


class GoalHook:
    """目标驱动 hook：让 agent 围绕一个目标持续运行，直到确认完成。

    **完成判定有两条（满足其一即认为完成）**：
    1. 模型调用 ``goal_complete`` 工具（在 after_tool_call 中标记完成）；
    2. 构造时传入的 ``checker(ctx) -> bool`` 返回 True（自定义检查，比如检查文件已生成）。

    **未完成时**：finish_turn 往上下文追加一条「目标提醒」消息并返回 "continue"，
    让模型继续干活；提醒次数达到 ``max_reminders`` 后不再继续（返回 "end"）。

    用法::

        goal = GoalHook("把结果写入 notes/out.txt")
        agent = Agent(
            provider,
            tools=[read, write, bash, *goal.tools()],   # 把 goal_complete 工具加进来
            system_prompt="...",
            after_tool_call=goal.after_tool_call,
            finish_turn=goal.finish_turn,
            max_steps=10,
        )
    """

    def __init__(
        self,
        goal: str,
        *,
        checker: Callable[[TurnContext], bool] | None = None,
        max_reminders: int = 3,
    ) -> None:
        self.goal = goal
        self.checker = checker
        self.max_reminders = max_reminders

        self.completed = False            # 是否已完成
        self.completed_summary: str | None = None
        self.reminders_sent = 0           # 已发送的目标提醒次数

    # ---------- 工具 ----------

    def tools(self) -> list[Tool]:
        """返回需要注册给 Agent 的工具（goal_complete）。"""
        async def _goal_complete(tool_call_id: str, params: GoalCompleteParams,
                                 on_update=None) -> ToolResult:
            return ToolResult(
                content=f"已确认目标完成：{params.summary}",
                structured_content={"goal": self.goal, "summary": params.summary},
            )

        return [Tool(
            name="goal_complete",
            description=(
                f"当你确认已经完成目标「{self.goal}」时调用此工具，"
                "并简要说明完成情况。调用后任务将结束。"
            ),
            parameters=GoalCompleteParams,
            execute=_goal_complete,
            execution_mode="sequential",
        )]

    # ---------- 完成判定 ----------

    def is_complete(self, ctx: TurnContext | None = None) -> bool:
        """当前目标是否已完成（goal_complete 被调用，或 checker 判定通过）。"""
        if self.completed:
            return True
        if self.checker is not None and ctx is not None:
            try:
                if self.checker(ctx):
                    self.completed = True
            except Exception:
                # checker 本身出错不应影响主流程
                pass
        return self.completed

    # ---------- hooks ----------

    async def after_tool_call(self, ctx: AfterToolCallContext) -> AfterToolCallResult | None:
        """模型成功调用 goal_complete 时标记完成。"""
        if ctx.tool_name == "goal_complete" and not ctx.is_error:
            self.completed = True
            args = ctx.args
            summary = getattr(args, "summary", None)
            if summary is None and isinstance(args, dict):
                summary = args.get("summary")
            self.completed_summary = summary
        return None

    async def finish_turn(self, ctx: TurnContext) -> str | None:
        """一轮结束：完成则结束；未完成则追加提醒让模型继续。"""
        if self.is_complete(ctx):
            return "end"
        if self.reminders_sent >= self.max_reminders:
            return "end"
        self.reminders_sent += 1
        ctx.messages.append(Message.user(
            f"【目标提醒】目标尚未完成：{self.goal}\n"
            "请继续执行；确认完成后请调用 goal_complete 工具。"
        ))
        return "continue"


# ==================== DangerousCommandGuard ====================


# 常见危险命令模式（正则）
DEFAULT_DANGEROUS_PATTERNS: tuple[str, ...] = (
    r"\brm\s+-rf\b",
    r"\bmkfs\b",
    r"\bdd\s+if=",
    r"\bshutdown\b",
    r"\breboot\b",
    r":\(\)\s*\{",
    r"\bformat\s+[a-z]:",
    r"del\s+/[fsq]",
)


class DangerousCommandGuard:
    """拦截危险 shell 命令（before_tool_call）。

    默认拦截 ``rm -rf``、``mkfs``、``dd if=``、``shutdown``、``reboot`` 等；
    可以通过 ``patterns`` 自定义正则列表，``tool_names`` 指定只检查哪些工具（默认 bash）。
    """

    def __init__(
        self,
        patterns: tuple[str, ...] | list[str] | None = None,
        tool_names: tuple[str, ...] = ("bash",),
    ) -> None:
        self.patterns = tuple(patterns) if patterns is not None else DEFAULT_DANGEROUS_PATTERNS
        self.tool_names = set(tool_names)

    async def before_tool_call(self, ctx: BeforeToolCallContext) -> BeforeToolCallResult | None:
        if ctx.tool_name not in self.tool_names:
            return None
        args = ctx.args
        command = args.get("command") if isinstance(args, dict) else getattr(args, "command", None)
        if not isinstance(command, str):
            return None
        for pattern in self.patterns:
            if re.search(pattern, command, flags=re.IGNORECASE):
                return BeforeToolCallResult(
                    block=True,
                    reason=f"危险命令被拦截（匹配规则 {pattern!r}）：{command[:100]}",
                )
        return None


# ==================== ToolCallLimitHook ====================


class ToolCallLimitHook:
    """限制整个任务里的工具调用总次数（before_tool_call + finish_turn）。"""

    def __init__(self, max_calls: int = 20) -> None:
        self.max_calls = max_calls
        self.call_count = 0

    async def before_tool_call(self, ctx: BeforeToolCallContext) -> BeforeToolCallResult | None:
        if self.call_count >= self.max_calls:
            return BeforeToolCallResult(
                block=True,
                reason=f"已达到工具调用次数上限（{self.max_calls} 次），请直接给出最终答案。",
            )
        self.call_count += 1
        return None

    async def finish_turn(self, ctx: TurnContext) -> str | None:
        """达到上限的这一轮结束后停止循环。"""
        return "end" if self.call_count >= self.max_calls else None


# ==================== TruncateToolOutputHook ====================


class TruncateToolOutputHook:
    """截断过长的工具输出（after_tool_call），避免撑爆上下文。"""

    def __init__(self, max_chars: int = 4000) -> None:
        self.max_chars = max_chars

    async def after_tool_call(self, ctx: AfterToolCallContext) -> AfterToolCallResult | None:
        content = ctx.result.content or ""
        if len(content) <= self.max_chars:
            return None
        truncated = (
            content[:self.max_chars]
            + f"\n...[输出过长已截断，原 {len(content)} 字符]"
        )
        return AfterToolCallResult(content=truncated)


# ==================== StatsHook ====================


@dataclass
class HookStats:
    """统计结果快照。"""

    turns: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    tool_names: dict[str, int] | None = None


class StatsHook:
    """统计轮次、工具调用次数与错误数（after_tool_call + finish_turn）。"""

    def __init__(self) -> None:
        self.turns = 0
        self.tool_calls = 0
        self.tool_errors = 0
        self.tool_names: dict[str, int] = {}

    async def after_tool_call(self, ctx: AfterToolCallContext) -> AfterToolCallResult | None:
        self.tool_calls += 1
        self.tool_names[ctx.tool_name] = self.tool_names.get(ctx.tool_name, 0) + 1
        if ctx.is_error:
            self.tool_errors += 1
        return None

    async def finish_turn(self, ctx: TurnContext) -> str | None:
        self.turns += 1
        return None

    def summary(self) -> str:
        return (
            f"轮次={self.turns}, 工具调用={self.tool_calls}, "
            f"工具错误={self.tool_errors}, 工具分布={self.tool_names}"
        )
