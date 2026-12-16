# workflow 并行能力设计

> 状态：已实现（`flow/parallel.py`、`tests/test_parallel.py`、`examples/parallel_demo.py`）
> 目标：给编排层加「并行执行」——把一份任务拆成多份，同时对每份跑同一个子流程，最后汇总结果。

## 1. 参照

PocketFlow 的并行是「批处理式」：`AsyncParallelBatchNode` / `AsyncParallelBatchFlow`
用 `asyncio.gather` 把同一段逻辑在一批输入上并行跑。我们沿用这个思路，但做成
**可组合的节点**，而不是整条 Flow 的变体。

## 2. 两种方案

### 方案 A：并行节点 `ParallelNode`（推荐）

一个 `Node`，内部持有「子 Flow + 拆分函数 split + 汇总函数 join」：

- `exec(payload)`：`split(payload)` 得到一批 item → 对每个 item `asyncio.gather` 并行跑子 Flow → `join` 汇总 → 返回 `(next_action, 汇总结果)`。
- 好处：是一个普通节点，能放在现有 flow 的任意位置、可嵌套、复用现有 `Flow`/`Node`，不需要新概念。

### 方案 B：并行 Flow `ParallelFlow`

仿 PocketFlow 的 `AsyncParallelBatchFlow`，把整条 flow 在一批输入上并行跑。

- 好处：最贴近 PocketFlow。
- 缺点：粒度粗——只能并行整条流程，不能只并行其中一段。

**选 A**：灵活、可组合，符合我们「节点 + action」的既有模型。

## 3. 具体 API（设计，非实现）

```python
# src/react_agent/flow/parallel.py（新文件）

SplitFn = Callable[[Any], list[Any]]          # 一个 payload → 多个子输入
JoinFn = Callable[[list], Any]                # 多个子结果 → 一个汇总结果

class ParallelNode(Node):
    def __init__(
        self,
        subflow: Flow,                        # 对每个 item 都跑这条子流程
        *,
        split: SplitFn,                       # 怎么拆
        join: JoinFn | None = None,           # 怎么合；缺省时直接返回结果列表
        next_action: str = "default",         # 结束后走哪条边
        fail_fast: bool = False,              # True=任一分支失败立即抛；False=收集错误继续
        **kwargs,                             # name / max_retries / wait 等透传 Node
    ): ...

    async def exec(self, payload) -> NodeOutput:
        items = self.split(payload)
        if self.fail_fast:
            results = await asyncio.gather(*(self._run_branch(i) for i in items))
        else:
            results = await asyncio.gather(
                *(self._run_branch(i) for i in items), return_exceptions=True,
            )
        merged = self.join(results) if self.join is not None else results
        return self.next_action, merged

    async def _run_branch(self, item):
        _, value = await self.subflow.run(item)   # 只取子流程的最终 payload
        return value
```

要点：

- **`split` / `join` 由使用方提供**，`ParallelNode` 只负责「并行调度 + 收集」，不关心拆成什么、怎么合。
- **默认 `fail_fast=False`**：单个分支失败不拖垮整体，异常对象会留在结果列表里，由 `join` 决定怎么处理（agent 场景更适合这种容错）。
- **`join` 缺省**：直接返回结果列表（够用场景就不必写汇总函数）。

## 4. 约束（重要）

- **并行分支内部必须是无状态节点**（如 `LLMNode` / `ToolNode`）。asyncio 是单线程，但
  多个分支会在 `await` 处交错执行，若子流程里有共享可变状态（如 review demo 里的 `State`），
  会相互串扰。文档与示例里要写明这条约定。
- `subflow.run` 复用的是同一个 `Flow` 对象，只要其节点无状态就是安全的。

## 5. 示例用法（实现后补 demo）

两个候选，选其一做成 `examples/`：

1. **并行查多个城市天气**：`split = 城市列表`，子 Flow 是「查一个城市的天气」，
   `join = 拼成一段汇总`，再接一个 `LLMNode` 总结。最能体现「多个 curl 并行」。
2. **并行出多份草稿**：在 review workflow 里，把「写一版草稿」的子流程对 3 份输入并行跑，
   `join` 挑出（或合并）最优一版，再走审核。

倾向选 1：更直观地体现并行（多个网络请求同时进行），子流程天然无状态。

## 6. 测试计划（不花 API）

用 `asyncio.sleep` 的假节点测：

- **正确性**：3 个分支都执行、结果按序收集、`join` 拿到汇总。
- **并行性**：3 个各睡 0.2s 的分支，总耗时 ≈ 0.2s 而非 0.6s（证明真并行）。
- **容错**：一个分支抛异常 + `fail_fast=False`，其余分支结果仍在、异常对象在结果列表里。
- **fail_fast**：一个分支抛异常 + `fail_fast=True`，整体立即失败。

## 7. 涉及文件

- 新增：`src/react_agent/flow/parallel.py`（`ParallelNode`）
- 新增：`tests/test_parallel.py`
- 新增：`examples/parallel_demo.py`（实现后）
- 可能微调：`src/react_agent/flow/__init__.py` 导出 `ParallelNode`
