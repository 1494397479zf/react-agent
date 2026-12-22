"""上下文管理：估算 token 用量、超预算时裁剪最旧的消息。

分两步理解：

1. **估算 token**：每次调模型前，要知道当前上下文大概占了多少 token。
   - 若历史里有 assistant 的 ``usage``（上一次真实请求的用量），就用它作为
     「前面那部分」的准确 token 数，再把之后新增的消息估算加上去；
   - 没有 usage 时，退化为按字符估算（中文约 1 字/ token，其余约 4 字符/token）。
2. **裁剪**：超过预算时，从最旧的消息开始丢弃，但保证：
   - 第一条 system 消息永远保留；
   - 最近 ``keep_recent`` 条消息（约等于最近几轮）保留；
   - assistant 的 ``tool_calls`` 和对应的 tool 结果**成组删除**，不能拆开
     （只删一半会导致模型协议报错）。
"""
from __future__ import annotations

import json
import math
from collections import deque

from .messages import Message, Role

# 每条消息的固定开销（角色标记、格式符号等），粗略按 4 token 算
_MESSAGE_OVERHEAD_TOKENS = 4

# 摘要消息的标记前缀：用它识别「这条消息是之前对话的摘要」
SUMMARY_PREFIX = "[历史摘要]\n"

# 让模型生成摘要时的系统提示词
SUMMARIZE_SYSTEM_PROMPT = (
    "你是一个对话摘要助手。请把下面的对话记录压缩成简洁的中文摘要，"
    "重点保留：用户的目标与偏好、已确认的事实、已做出的决定、"
    "工具调用得到的关键结果、尚未完成的事项。不要编造对话里没有的信息。"
    "直接输出摘要正文，不要加额外说明。"
)


def _estimate_text_tokens(text: str) -> int:
    """估算一段文本的 token 数：CJK 字符按 1 token/字，其余按 4 字符/token。"""
    cjk = 0
    for ch in text:
        code = ord(ch)
        # 常见中文字符 / 中文标点 / 全角符号
        if (
            0x4E00 <= code <= 0x9FFF
            or 0x3000 <= code <= 0x303F
            or 0xFF00 <= code <= 0xFFEF
        ):
            cjk += 1
    other = len(text) - cjk
    return cjk + math.ceil(other / 4)


def estimate_message_tokens(message: Message) -> int:
    """估算单条消息的 token 数。"""
    tokens = _MESSAGE_OVERHEAD_TOKENS

    if message.content:
        tokens += _estimate_text_tokens(message.content)
    if message.reasoning_content:
        tokens += _estimate_text_tokens(message.reasoning_content)

    # 工具调用的名字和参数也算在上下文里
    if message.tool_calls:
        for tool_call in message.tool_calls:
            arguments = tool_call.arguments
            if not isinstance(arguments, str):
                arguments = json.dumps(arguments, ensure_ascii=False, default=str)
            tokens += _estimate_text_tokens(tool_call.name)
            tokens += _estimate_text_tokens(arguments)
            tokens += _MESSAGE_OVERHEAD_TOKENS

    return tokens


def estimate_messages_tokens(messages: list[Message]) -> int:
    """对一组消息做纯字符估算（不考虑 usage）。"""
    return sum(estimate_message_tokens(m) for m in messages)


def estimate_context_tokens(messages: list[Message]) -> int:
    """估算当前上下文占用的 token 数。

    优先使用最近一条成功的 assistant 消息里的 ``usage``（这是上一次请求
    的真实用量，比较准），再加上它之后新增消息的估算；找不到 usage 时
    退化为对全部消息做字符估算。
    """
    usage_tokens = 0
    last_usage_index: int | None = None

    for index, message in enumerate(messages):
        if message.role != Role.ASSISTANT or message.usage is None:
            continue
        if message.stop_reason in ("error", "aborted", "cancelled"):
            continue
        total = message.usage.total_tokens or (
            message.usage.input_tokens + message.usage.output_tokens
        )
        if total > 0:
            usage_tokens = total
            last_usage_index = index

    if last_usage_index is None:
        return estimate_messages_tokens(messages)

    trailing = estimate_messages_tokens(messages[last_usage_index + 1:])
    return usage_tokens + trailing


def _group_for_trimming(messages: list[Message]) -> list[list[Message]]:
    """把消息分组：assistant(tool_calls) + 紧随其后的 tool 结果 必须作为一组删除。"""
    groups: list[list[Message]] = []
    i = 0
    n = len(messages)
    while i < n:
        message = messages[i]
        if message.role == Role.ASSISTANT and message.tool_calls:
            j = i + 1
            while j < n and messages[j].role == Role.TOOL:
                j += 1
            groups.append(messages[i:j])
            i = j
        else:
            groups.append([message])
            i += 1
    return groups


def trim_messages(
    messages: list[Message],
    max_tokens: int,
    *,
    keep_recent: int = 4,
) -> list[Message]:
    """把消息列表裁剪到 ``max_tokens`` 以内（按字符估算）。

    裁剪策略：
    - 第一条 system 消息固定保留；
    - 从最旧的消息组开始丢，直到估算 token <= max_tokens；
    - 至少保留最近 ``keep_recent`` 条消息（不含 system）；
    - 工具调用和它的结果作为整体，要么都留、要么都删。
    """
    if not messages:
        return []

    # 拆出最前面的 system 消息
    system_messages: list[Message] = []
    rest = list(messages)
    if rest and rest[0].role == Role.SYSTEM:
        system_messages.append(rest[0])
        rest = rest[1:]

    groups: deque[list[Message]] = deque(_group_for_trimming(rest))

    # 当前剩余消息总数（用于判断是否还能继续删、又不违反 keep_recent）
    remaining_count = sum(len(g) for g in groups)

    def total_tokens() -> int:
        kept = [m for group in groups for m in group]
        return estimate_messages_tokens(system_messages + kept)

    while len(groups) > 1 and total_tokens() > max_tokens:
        oldest = groups[0]
        # 删掉最旧的一组后，剩余消息数是否仍能满足 keep_recent
        if remaining_count - len(oldest) < keep_recent:
            break
        groups.popleft()
        remaining_count -= len(oldest)

    return system_messages + [m for group in groups for m in group]


# ==================== 摘要压缩 ====================


def is_summary_message(message: Message) -> bool:
    """判断一条消息是不是「历史摘要」消息。"""
    return message.role == Role.USER and (message.content or "").startswith(SUMMARY_PREFIX)


def _format_for_summary(messages: list[Message]) -> str:
    """把一批消息拼成给摘要模型看的文本（单条过长时截断）。"""
    lines: list[str] = []
    for message in messages:
        content = (message.content or "").strip()
        if message.role == Role.ASSISTANT and message.tool_calls:
            calls = "; ".join(f"{tc.name}({tc.arguments})" for tc in message.tool_calls)
            content = (content + f" [调用了工具: {calls}]").strip()
        if not content:
            continue
        lines.append(f"[{message.role.value}] {content[:2000]}")
    return "\n".join(lines)


async def summarize_messages(
    provider,
    messages: list[Message],
    previous_summary: str | None = None,
) -> str:
    """调用模型把旧消息压缩成一段摘要（已有旧摘要时在其基础上更新）。"""
    parts: list[str] = []
    if previous_summary:
        parts.append(
            "已有摘要（请在此基础上补充更新，保留原有要点）：\n" + previous_summary.strip()
        )
    parts.append("需要压缩的对话记录：\n" + _format_for_summary(messages))

    response = await provider.chat_with_retry(messages=[
        {"role": "system", "content": SUMMARIZE_SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(parts)},
    ])
    if response.finish_reason == "error" or not (response.content or "").strip():
        raise RuntimeError(f"生成摘要失败: {response.content or response.finish_reason}")
    return response.content.strip()


async def compact_messages(
    provider,
    messages: list[Message],
    max_tokens: int,
    *,
    keep_recent: int = 4,
) -> list[Message]:
    """超预算时用「摘要消息」替换被裁掉的旧消息，返回新的消息列表。

    结果结构：``系统消息 + 一条摘要消息 + 保留的最近消息``。
    - 旧消息交给模型压缩成摘要（已有旧摘要时合并更新）；
    - 系统消息原样保留；
    - 最近 ``keep_recent`` 条消息保留；
    - 工具调用和对应结果仍然成组（复用 ``trim_messages`` 的分组逻辑）。
    不修改传入的 ``messages``。
    """
    # 1. 拆出开头的 system 消息
    system_messages: list[Message] = []
    rest = list(messages)
    while rest and rest[0].role == Role.SYSTEM:
        system_messages.append(rest.pop(0))

    # 2. 拆出已有的摘要消息（如果有）
    existing_summary = ""
    for i, message in enumerate(rest):
        if is_summary_message(message):
            existing_summary = (message.content or "")[len(SUMMARY_PREFIX):].strip()
            rest.pop(i)
            break

    body = rest
    if not body:
        return system_messages

    # 3. 决定哪些留下（预算内、保留最近 keep_recent 条）
    kept = trim_messages(body, max_tokens, keep_recent=keep_recent)
    dropped_count = len(body) - len(kept)
    dropped = body[:dropped_count]

    if not dropped:
        # 字符估算没超、但 usage 估算超了（或预算极紧）：强制压掉一部分旧消息
        if len(body) > keep_recent:
            kept = trim_messages(body, max(1, max_tokens // 2), keep_recent=keep_recent)
            dropped = body[:len(body) - len(kept)]
        if not dropped:
            return messages   # 没有可压缩的内容，原样返回

    # 4. 请模型生成（或更新）摘要
    summary_text = await summarize_messages(provider, dropped, previous_summary=existing_summary or None)
    summary_message = Message.user(SUMMARY_PREFIX + summary_text)

    # 5. 摘要本身也占 token：加入后若仍超预算，再把 kept 从旧到新裁一点
    fixed_tokens = estimate_messages_tokens(system_messages + [summary_message])
    remaining_budget = max_tokens - fixed_tokens
    if remaining_budget > 0:
        kept = trim_messages(kept, remaining_budget, keep_recent=keep_recent)

    return system_messages + [summary_message] + kept
