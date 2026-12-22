"""核心循环：ReAct 的 Thought→Action→Observation 主循环。

这是整个项目的心脏。它做的事用一句话概括：

    反复问模型「下一步做什么」——
    如果模型要调工具，就执行工具、把结果作为 Observation 喂回去；
    如果模型给出最终答案，就结束。

循环只保留自主决策必需的能力，交互式消息队列、上下文压缩等不在核心范围内。

终止条件（任意满足其一即停）：
1. 模型返回最终答案（没有工具调用）
2. 模型报错 / 被中止（finish_reason 为 error/aborted）
3. 达到 max_steps 上限（防死循环）
"""
from __future__ import annotations

import time
from typing import Any, Awaitable, Callable

from ..llm.base import LLMProvider
from .context import (
    compact_messages,
    estimate_context_tokens,
    estimate_messages_tokens,
    trim_messages,
)
from .events import (
    AgentEnd,
    ContextTrimmed,
    MessageEnd,
    MessageStart,
    MessageUpdate,
    ToolExecutionEnd,
    ToolExecutionStart,
    TurnEnd,
    TurnStart,
)
from .hooks import (
    AfterToolCallContext,
    AfterToolCallResult,
    BeforeToolCallContext,
    BeforeToolCallResult,
    TurnContext,
)
from .messages import Message, Role
from .tools import Tool, ToolResult

# 事件发布回调：接收一个事件对象，可能是 async 函数
Emit = Callable[[Any], Awaitable[None] | None]


async def run_loop(
    messages: list[Message],
    tools: list[Tool],
    provider: LLMProvider,
    emit: Emit,
    *,
    model: str | None = None,
    reasoning_effort: str | None = None,
    temperature: float = 0.7,
    max_tokens: int = 4096,
    max_steps: int = 20,
    max_context_tokens: int | None = None,
    reserve_tokens: int | None = None,
    keep_recent: int = 4,
    summarize_context: bool = True,
    before_tool_call: Callable[..., Awaitable[BeforeToolCallResult | None] | None] | None = None,
    after_tool_call: Callable[..., Awaitable[AfterToolCallResult | None] | None] | None = None,
    finish_turn: Callable[..., Awaitable[str | None] | None] | None = None,
) -> None:
    """执行一次完整的 ReAct 循环。

    注意：``messages`` 会就地追加（assistant 消息、工具结果消息），
    事件通过 ``emit`` 对外发布。
    """
    # 工具名 -> 工具对象，执行时快速查找
    tool_map: dict[str, Tool] = {t.name: t for t in tools}

    await emit(TurnStart())

    for _ in range(max_steps):
        # ============ 第 1 步：组装本轮请求 ============
        # 若设了上下文上限：估算 token，超预算就压缩上下文
        # - 默认用「摘要压缩」：旧消息压成摘要留在历史里（替换掉原消息）
        # - 摘要失败或关闭 summarization 时退回纯裁剪（只影响发给模型的副本）
        request_messages = messages
        if max_context_tokens:
            # 给模型输出预留空间，剩余部分才是历史上下文可用的预算
            reserve = reserve_tokens if reserve_tokens is not None else max_tokens
            budget = max(1, max_context_tokens - reserve)
            tokens_before = estimate_context_tokens(messages)
            if tokens_before > budget:
                count_before = len(messages)
                if summarize_context:
                    try:
                        compacted = await compact_messages(
                            provider, messages, budget, keep_recent=keep_recent,
                        )
                        # 就地替换历史：摘要消息留在 messages 里，下次不会重复摘要
                        messages[:] = compacted
                        request_messages = messages
                    except Exception:
                        # 摘要失败（比如模型报错）不能影响主流程 → 退回纯裁剪
                        request_messages = trim_messages(messages, budget, keep_recent=keep_recent)
                else:
                    request_messages = trim_messages(messages, budget, keep_recent=keep_recent)
                await emit(ContextTrimmed(
                    removed_messages=count_before - len(request_messages),
                    messages_before=count_before,
                    messages_after=len(request_messages),
                    tokens_before=tokens_before,
                    tokens_after=estimate_messages_tokens(request_messages),
                ))

        # 把内部 Message 转成 OpenAI 字典；工具转成 function 列表
        llm_messages = [m.to_llm_message() for m in request_messages]
        tool_schemas = _build_tool_schemas(tools)

        # ============ 第 2 步：流式请求模型 ============
        # 先放一个「占位」assistant 消息，边流式边往里填内容
        assistant = Message(role=Role.ASSISTANT)
        messages.append(assistant)
        await emit(MessageStart(message=assistant))

        # 流式回调：每到一个分片，就往 assistant 上拼，并发消息更新事件
        async def on_content_delta(text: str) -> None:
            assistant.content = (assistant.content or "") + text
            await emit(MessageUpdate(message=assistant))

        async def on_thinking_delta(text: str) -> None:
            assistant.reasoning_content = (assistant.reasoning_content or "") + text
            await emit(MessageUpdate(message=assistant))

        resp = await provider.chat_stream_with_retry(
            messages=llm_messages,
            tools=tool_schemas,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            on_content_delta=on_content_delta,
            on_thinking_delta=on_thinking_delta,
        )

        # 用最终结果覆盖（流式累积后，以接入层返回的权威结果为准）
        assistant.content = resp.content
        assistant.reasoning_content = resp.reasoning_content
        assistant.tool_calls = resp.tool_calls
        assistant.stop_reason = resp.finish_reason
        assistant.usage = resp.usage
        await emit(MessageEnd(message=assistant))

        # ============ 第 3 步：硬退出（报错/中止） ============
        if resp.finish_reason in ("error", "aborted", "cancelled"):
            break

        # ============ 第 4 步：有工具调用 → 执行并回填 ============
        # 若 finish_reason == "length"，说明响应被 token 上限截断，工具参数可能残缺：
        # 仍要走统一处理流程，但把这一批工具调用全部判失败、不执行，让模型重发。
        truncated = resp.finish_reason == "length"
        if resp.tool_calls and (truncated or resp.should_execute_tools()):
            tool_results = await _execute_tool_calls(
                assistant=assistant,
                tool_calls=resp.tool_calls,
                tool_map=tool_map,
                messages=messages,
                emit=emit,
                truncated=truncated,
                before_tool_call=before_tool_call,
                after_tool_call=after_tool_call,
            )
            messages.extend(tool_results)
            await emit(TurnEnd(message=assistant, tool_results=tool_results))

            decision = await _finish_turn(finish_turn, TurnContext(
                message=assistant, tool_results=tool_results, messages=messages,
            ))
            if decision == "end":
                break
            continue  # 还有工具调用，回到循环开头继续问模型

        # ============ 第 5 步：没有工具调用 → 最终答案，正常结束 ============
        await emit(TurnEnd(message=assistant, tool_results=[]))
        decision = await _finish_turn(finish_turn, TurnContext(
            message=assistant, tool_results=[], messages=messages,
        ))
        if decision != "continue":
            break

    await emit(AgentEnd(messages=messages))


# ==================== 辅助函数 ====================


def _build_tool_schemas(tools: list[Tool]) -> list[dict[str, Any]] | None:
    """把工具列表转成 OpenAI function 格式（无工具时返回 None）。"""
    if not tools:
        return None
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.json_schema(),
            },
        }
        for t in tools
    ]


async def _finish_turn(finish_turn, ctx: TurnContext) -> str | None:
    """调用 finish_turn 钩子（如果提供），返回 "continue" / "end" / None。"""
    if finish_turn is None:
        return None
    return await finish_turn(ctx)


async def _execute_tool_calls(
    *,
    assistant: Message,
    tool_calls: list,
    tool_map: dict[str, Tool],
    messages: list[Message],
    emit: Emit,
    truncated: bool,
    before_tool_call,
    after_tool_call,
) -> list[Message]:
    """执行一批工具调用，返回对应的 tool 结果消息列表。"""
    results: list[Message] = []

    for tc in tool_calls:
        await emit(ToolExecutionStart(tool_call_id=tc.id, tool_name=tc.name, args=tc.arguments))
        start = time.perf_counter()

        if truncated:
            # 截断兜底：参数可能不完整，不执行，直接报错让模型重发
            result = ToolResult.error(f"工具 {tc.name} 未执行：响应被截断，参数可能不完整")
            is_error = True
        else:
            result, is_error = await _run_one_tool(
                tc, tool_map, messages, assistant, before_tool_call, after_tool_call,
            )

        duration_ms = (time.perf_counter() - start) * 1000
        await emit(ToolExecutionEnd(
            tool_call_id=tc.id, tool_name=tc.name,
            result=result, is_error=is_error, duration_ms=duration_ms,
        ))

        # 工具结果 → 一条 tool 消息，回填进上下文，让模型下一轮能看到
        tool_msg = Message.tool(result.content, tc.id, tc.name, is_error=is_error)
        results.append(tool_msg)
        await emit(MessageStart(message=tool_msg))
        await emit(MessageEnd(message=tool_msg))

    return results


async def _run_one_tool(
    tc,
    tool_map: dict[str, Tool],
    messages: list[Message],
    assistant: Message,
    before_tool_call,
    after_tool_call,
) -> tuple[ToolResult, bool]:
    """执行单个工具调用，返回 (结果, 是否出错)。

    流程：查工具 → 参数校验 → before 钩子（可拦截）→ 执行 → after 钩子（可改写）。
    全程不抛异常：任何失败都转成 is_error=True 的结果。
    """
    tool = tool_map.get(tc.name)
    if tool is None:
        return ToolResult.error(f"工具 {tc.name} 不存在"), True

    # 1. 参数校验（失败 → 错误结果）
    try:
        params = tool.validate(tc.arguments)
    except Exception as exc:
        return ToolResult.error(f"工具 {tc.name} 参数校验失败: {exc}"), True

    # 2. before_tool_call 钩子（用于权限/拦截）
    if before_tool_call is not None:
        br = await before_tool_call(BeforeToolCallContext(
            message=assistant, tool_call_id=tc.id, tool_name=tc.name,
            args=params, messages=messages,
        ))
        if br is not None and br.block:
            result = ToolResult.error(br.reason or f"工具 {tc.name} 被阻止执行")
            result.terminate = br.terminate
            return result, True

    # 3. 执行（异常 → 错误结果）
    try:
        result = await tool.execute(tc.id, params)
    except Exception as exc:
        result = ToolResult.error(str(exc))
    is_error = result.is_error

    # 4. after_tool_call 钩子（可改写结果的部分字段）
    if after_tool_call is not None:
        ar = await after_tool_call(AfterToolCallContext(
            message=assistant, tool_call_id=tc.id, tool_name=tc.name,
            args=params, result=result, is_error=is_error,
        ))
        if ar is not None:
            if ar.content is not None:
                result.content = ar.content
            if ar.is_error is not None:
                result.is_error = ar.is_error
                is_error = ar.is_error
            if ar.terminate is not None:
                result.terminate = ar.terminate

    # 注：result.terminate 字段 v1 暂未消费（保留作为后续「提前终止批次」的扩展点）
    return result, is_error
