# Workflow 编排设计调研

> 目标：了解主流开源项目中「workflow 编排」的几种设计范式，为我们的编排层选型提供依据。
> 调研范围：PocketFlow（极简链式）、LangGraph（图/状态机）、Google ADK（workflow agents 组合）。
> 说明：只做了浅层对比（README + 核心 API），不追求覆盖实现细节。

## 1. 链式节点：PocketFlow

核心代码不到 100 行（`pocketflow/__init__.py`），全部概念就几个类：

- **BaseNode**：节点三阶段 `prep(shared) → exec(prep_res) → post(shared, prep_res, exec_res)`；
  `post` 的返回值就是 `action`。
- **Node**：在 BaseNode 上加了 `max_retries` / `wait` 重试；`exec_fallback` 处理最终失败。
- **Flow**：持有起始节点，循环执行 `curr = curr.successors.get(action)` 直到没有后继。
- **共享状态**：所有节点通过同一个 `shared` dict 读写状态（而不是节点间传 payload）。
- **连线**：`node - "action" >> other`（运算符重载），支持 `BatchNode` / `BatchFlow` 做批量；
  `AsyncNode` / `AsyncFlow` 提供异步版本；`AsyncParallelBatchNode` 用 `asyncio.gather` 做并行批处理。

**特点**：极小、零依赖、好理解；节点间靠 action 跳转，能表达分支和循环（例如 agent 的
"decide → search → decide" 环）。**局限**：没有内建的汇合/并行图语义、没有持久化、
没有上下文/状态合并规则，规模大了以后图结构靠代码隐式表达。

## 2. 图 / 状态机：LangGraph

定位是「构建有状态 agent 的低层编排框架」，核心抽象是 **StateGraph**：

- 节点是普通函数/可调用对象，读写的是一份**共享 State**（TypedDict / pydantic）。
- 边：`add_edge(start, end)` 普通边；`add_conditional_edges(...)` 条件边；
  节点可返回 `Command` 对象直接指定「跳到哪 + 更新哪些状态」。
  另有 `Send` 用于 map 式并行分发。
- 编译成 `CompiledStateGraph`，支持 **checkpoint**（断点恢复/持久化）、
  **human-in-the-loop**（interrupt）、循环和并行分支。
- 生态：配 LangSmith 做可视化追踪与评测。

**特点**：表达能力最强（分支、循环、并行、状态合并、持久化、人工介入），
代价是概念多、学习成本高，适合「长时运行、有状态、需要容错」的生产级 agent。

## 3. 组合式 workflow agents：Google ADK

ADK 把编排放在「Agent 组合」层面，没有单独的图 API：

- `SequentialAgent`：按顺序执行子 agent；
- `ParallelAgent`：并行执行子 agent；
- `LoopAgent`：循环执行子 agent 直到条件满足；
- 三者都可以嵌套、包一个 LLM agent，形成树状结构。

**特点**：直观、贴近「多 agent 流水线」；状态通过 session state 传递；
**局限**：编排粒度是「agent」而不是「任意节点」，细粒度控制不如前两者。

## 4. 对比

| 维度 | PocketFlow / Node+Flow | LangGraph | ADK workflow agents |
|---|---|---|---|
| 抽象 | 节点 + action 跳转 | 状态图（节点 + 边 + 状态） | 子 agent 组合（顺序/并行/循环） |
| 分支 | ✅ action 决定下一跳 | ✅ 条件边 / Command | ✅ 子 agent 内部逻辑 |
| 循环 | ✅（有环即可） | ✅ | ✅ LoopAgent |
| 并行 | ⚠️ 仅批处理节点 | ✅ Send 分发 | ✅ ParallelAgent |
| 持久化 / 断点恢复 | ❌ | ✅ checkpoint | ✅ session state |
| 学习/实现成本 | 极低（~100 行） | 高 | 中 |
| 适合场景 | 轻量、可控的流水线 | 生产级有状态 agent | 多 agent 协作 |

## 5. 我们的选择

我们的编排层采用 **Node + Flow（链式、action 跳转）**：

- 需求是「把若干步骤 / Agent 循环串起来」，分支 + 重试已覆盖；
- 全异步（`async def exec`），与项目主循环风格一致；
- 未做并行 / 持久化：目前用不到，且它们是复杂度的主要来源；
- 后续真需要并行，可在 Flow 上增加 `asyncio.gather` 模式，属增量扩展。

内置节点把三个核心能力接进编排：`LLMNode`（调模型）、`ToolNode`（调工具）、
`AgentNode`（跑一次完整 ReAct 循环）——见 `examples/workflow_agent_demo.py`。
