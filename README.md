# react-agent

> 基于大语言模型的 ReAct 机制的自主决策的实现 —— 手搓的 Python ReAct Agent Harness（不依赖 LangChain 等框架）

## 特性

- **统一 LLM 接入层**：归一化响应、Provider 抽象、声明式注册表、OpenAI 兼容后端（流式 / 重试 / DeepSeek 适配），换厂商只改配置
- **ReAct 主循环**：Thought → Action → Observation → Final Answer；事件流轨迹、Hook 扩展点；截断兜底、错误退出、`max_steps` 上限
- **workflow 编排层**：Node + Flow（action 决定下一跳），支持条件分支、循环、节点重试；`ParallelNode` 并行；Flow checkpoint 断点续跑
- **四个基础工具**：`read` / `write` / `edit` / `bash`（能力正交、可组合）
- **上下文管理**：token 估算（usage + 增量估算）、超预算摘要压缩（`[历史摘要]`、合并更新、失败回退裁剪）、工具调用成组不拆散
- **记忆机制**：对话记忆 `session.jsonl`（跨重启恢复）+ 长期记忆 `MEMORY.md` + `remember` / `recall` 工具
- **Hooks 预设**：`GoalHook`（目标驱动 + `goal_complete` 完成判定 / 自定义检查器）、危险命令拦截、工具调用次数上限、输出截断、统计；支持链式组合
- **交互式对话**：`python -m react_agent chat` 多轮问答 CLI（工具 + 记忆 + 上下文管理）
- **测试**：不花 API 的确定性测试（FakeProvider / StubProvider）

## 目录结构

```
src/react_agent/
├── llm/         统一 LLM 接入层（types / base / registry / openai_compat / factory）
├── agent/       ReAct 循环层（messages / tools / events / hooks / context / memory / loop / agent）
├── flow/        workflow 编排层（node / nodes / parallel / checkpoint）
├── tools/       基础工具（filesystem: read/write/edit；shell: bash；memory: remember/recall）
├── demo_cli.py  统一演示 CLI
├── chat.py      交互式对话 CLI
└── cli.py       入口（agent / chat / demo）
```

## 快速开始

```powershell
cd swhy_react
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
copy .env.example .env        # 填入 DEEPSEEK_API_KEY
```

## 常用命令

```powershell
python -m react_agent chat                  # 交互式多轮对话
python -m react_agent "你的任务"             # 单次任务

python -m react_agent demo list             # 列出所有演示
python -m react_agent demo tests            # 一键跑全部测试（不花 API）
python -m react_agent demo run checkpoint   # 断点续跑
python -m react_agent demo run context      # 上下文摘要压缩
python -m react_agent demo run weather 上海  # 查天气（bash + curl 自主完成）
python -m react_agent demo run review       # 审核-修订循环 workflow
python -m react_agent demo run parallel     # 并行查询多城市天气
python -m react_agent demo run memory-remember   # 记忆演示 1/2
python -m react_agent demo run memory-ask        # 记忆演示 2/2
python -m react_agent demo run goal              # 目标驱动 Hook（goal_complete）
```

## 文档

- [docs/design.md](docs/design.md) — 总体设计
- [docs/workflow-survey.md](docs/workflow-survey.md) — workflow 编排设计调研
- [docs/parallel-design.md](docs/parallel-design.md) — 并行节点设计
- [docs/checkpoint-design.md](docs/checkpoint-design.md) — Flow 断点续跑设计
- [docs/context-memory-summary.md](docs/context-memory-summary.md) — 上下文管理与记忆分层算法总结
- [docs/hooks-design.md](docs/hooks-design.md) — Hooks 机制与预设 Hook 设计
- [docs/plan.md](docs/plan.md) — 十日工作规划
- [docs/todo.md](docs/todo.md) — 待做清单
