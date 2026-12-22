# Hooks 机制与内置 Hook 预设设计

> 目标：在不侵入 ReAct 核心循环的前提下，通过 Hook 扩展「目标驱动 / 安全守卫 / 次数限制 / 输出截断 / 统计」等能力。

## 1. Hook 点（循环内置）

| Hook | 时机 | 返回值 | 能力 |
|---|---|---|---|
| `before_tool_call(ctx)` | 工具参数校验后、执行前 | `BeforeToolCallResult(block, reason, terminate)` | 拦截工具执行（权限、危险命令、次数限制） |
| `after_tool_call(ctx)` | 工具执行后、结果写回前 | `AfterToolCallResult(content, is_error, terminate)` | 改写结果（截断输出、标记状态） |
| `finish_turn(ctx)` | 每轮结束（assistant + 工具结果后） | `"continue"` / `"end"` / `None` | 决定循环是否继续（目标未完成时继续） |

`TurnContext.messages` 是**活的消息列表**：hook 可以往里追加消息（例如目标提醒），循环下一轮就会带给模型。

## 2. 内置 Hook 预设（`agent/hook_presets.py`）

| 类 | 使用 Hook 点 | 作用 |
|---|---|---|
| `GoalHook` | `after_tool_call` + `finish_turn` | 目标驱动 + **任务完成判断**；提供 `goal_complete` 工具 |
| `DangerousCommandGuard` | `before_tool_call` | 拦截危险 bash 命令（`rm -rf`、`mkfs`、`dd if=`、`shutdown` 等，可自定义正则） |
| `ToolCallLimitHook` | `before_tool_call` + `finish_turn` | 限制工具调用总次数；超限后拦截并结束 |
| `TruncateToolOutputHook` | `after_tool_call` | 截断过长的工具输出，保护上下文窗口 |
| `StatsHook` | `after_tool_call` + `finish_turn` | 统计轮次、工具调用次数、错误数、工具分布 |

### 组合工具

- `chain_before(h1, h2, ...)`：依次执行，任意一个 `block` 即生效
- `chain_after(h1, h2, ...)`：依次执行，后面的 hook 看到前面改写后的结果
- `chain_finish_turn(h1, h2, ...)`：任意一个返回 `"end"` 则结束；否则有 `"continue"` 则继续

## 3. GoalHook：任务完成判断机制

目标驱动：让 agent 围绕一个目标持续运行，直到「确认完成」。

**完成判定两条路径（满足其一）**：

1. **模型主动声明**：模型调用 `goal_complete(summary="...")` 工具 → `after_tool_call` 把 `completed` 置为 True 并记录 `completed_summary`；
2. **自定义检查器**：构造时传入 `checker(ctx) -> bool`（例如检查目标文件是否已生成且内容正确），`finish_turn` 时调用，返回 True 即完成。

**未完成时的循环推进**：

- `finish_turn` 往 `ctx.messages` 追加一条 `【目标提醒】...` 用户消息，并返回 `"continue"`；
- 下一轮模型会看到这条提醒，继续干活；
- 提醒次数达到 `max_reminders` 后返回 `"end"`（防止无限循环；循环本身的 `max_steps` 也是兜底）。

**状态字段**：`goal`、`completed`、`completed_summary`、`reminders_sent`。

**用法**：

```python
goal = GoalHook("把结果写入 notes/out.txt", checker=my_checker, max_reminders=2)
agent = Agent(
    provider,
    tools=[read, write, bash, *goal.tools()],   # 注册 goal_complete 工具
    system_prompt="...",
    after_tool_call=goal.after_tool_call,
    finish_turn=goal.finish_turn,
    max_steps=10,
)
await agent.prompt("请完成这个目标。")
```

## 4. 组合用法示例

```python
from react_agent.agent.hook_presets import (
    DangerousCommandGuard, GoalHook, StatsHook, TruncateToolOutputHook,
    chain_after, chain_before, chain_finish_turn,
)

goal = GoalHook("完成目标")
guard = DangerousCommandGuard()
limit = ToolCallLimitHook(max_calls=15)
truncate = TruncateToolOutputHook(max_chars=4000)
stats = StatsHook()

agent = Agent(
    provider,
    tools=[read, write, bash, *goal.tools()],
    before_tool_call=chain_before(guard.before_tool_call, limit.before_tool_call),
    after_tool_call=chain_after(goal.after_tool_call, stats.after_tool_call, truncate.after_tool_call),
    finish_turn=chain_finish_turn(goal.finish_turn, limit.finish_turn, stats.finish_turn),
    max_steps=20,
)
```

## 5. 验证

- `tests/test_hooks.py`（不花 API）覆盖：GoalHook（goal_complete / checker / max_reminders）、
  危险命令拦截、调用次数上限、输出截断、统计、三种 chain 组合。
- 演示：`python -m react_agent demo run goal`（`examples/goal_demo.py`）。
