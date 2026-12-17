# Flow 编排层 Checkpoint 设计

> 状态：已实现（`flow/checkpoint.py`、`flow/node.py`、`tests/test_checkpoint.py`）
> 目标：workflow 执行到一半中断（进程退出 / 报错 / 手动停）后，能从断点继续跑，不用从头再来。

## 1. 范围

- 只做 **Flow 编排层** 的 checkpoint（Agent 循环层的断点恢复不在本次范围）。
- 存储：**JSON 文件**，放在项目目录 `.checkpoints/<run_id>.json`（加入 `.gitignore`）。

## 2. 设计

### 2.1 CheckpointStore（`flow/checkpoint.py`）

负责文件读写，不关心流程逻辑：

```python
class CheckpointStore:
    def __init__(self, directory: str | Path = ".checkpoints"): ...
    def save(self, run_id: str, record: dict) -> None:  # 原子写入：先写临时文件再替换
    def load(self, run_id: str) -> dict | None:         # 不存在返回 None
    def delete(self, run_id: str) -> None:              # 清除某个任务的断点
```

### 2.2 记录内容（`<run_id>.json`）

每**执行完一个节点**就保存一次：

```json
{
  "run_id": "task-001",
  "status": "running",        // running | done | failed
  "next_node": "review",      // 下一个要执行的节点名；null 表示流程已结束
  "last_action": "pass",      // 上一个节点的返回值（最终返回用）
  "payload": "……",            // 传给下一个节点的数据（需可 JSON 序列化）
  "steps": 3,                 // 已执行的节点数
  "updated_at": "2026-12-16T19:40:00"
}
```

- 节点失败时：记录保持「上一个成功节点之后的 next_node」，重启后**重跑失败的那个节点**（节点自身还有 `max_retries` 兜底）。
- 流程正常结束：`status="done"`, `next_node=null`, 保存最后的 `last_action` 与 `payload`。

### 2.3 Flow 接口变化（`flow/node.py`）

```python
# 带 checkpoint 运行（可选参数，不影响现有调用）
action, payload = await flow.run(initial_payload, checkpoint="task-001")

# 断点恢复：从上次保存的 next_node 继续
action, payload = await flow.resume("task-001")
```

- 实现上 `run(..., checkpoint=id)` 和 `resume(id)` 共用同一个内部循环，只是起点不同。
- 通过**节点名**定位下一个节点：从 `flow.start` 遍历 `successors` 建立 `name → Node` 映射。
  - 重名节点会导致恢复时无法确定目标 → 使用 checkpoint 时要求节点名唯一（重名直接报错提示）。
- **payload 限制**：要存 JSON，所以 payload 必须可 JSON 序列化（str / dict / list / int 等）；序列化失败时给出明确报错信息。
- **不恢复节点闭包里的状态**：如 review demo 的共享 `State`，checkpoint 只保存 payload。
  有状态的流程要么把状态放进 payload，要么不能用断点恢复——文档里写明这条约定。

## 3. 不做的事

- 不做 Agent 循环层的消息级断点。
- 不做分布式 / 并发锁；同一 `run_id` 不要同时跑两份。
- 不做自动定时保存（只在每个节点完成后保存）。

## 4. 涉及文件

- 新增：`src/react_agent/flow/checkpoint.py`（`CheckpointStore`）
- 修改：`src/react_agent/flow/node.py`（`Flow.run` 加 `checkpoint` 参数、新增 `Flow.resume`）
- 修改：`src/react_agent/flow/__init__.py`（导出 `CheckpointStore`）
- 新增：`tests/test_checkpoint.py`
- 修改：`.gitignore`（忽略 `.checkpoints/`）

## 5. 测试计划（不花 API）

- 正常跑完：记录 `status="done"`，再次 `resume` 直接返回结束结果、不重跑节点。
- 中途失败：节点 2 抛异常 → 用全新的 Flow 对象 `resume` → 节点 1 **不再执行**，从节点 2 继续跑完。
- 断点记录内容：`next_node` / `payload` / `steps` 正确。
- `save` 原子写入、`load` 不存在返回 None、`delete` 有效。
