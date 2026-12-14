# ReAct Agent Harness 设计文档

> 课题：基于大语言模型的 ReAct 机制的自主决策的实现
> 语言：Python 3.11+ · 异步 asyncio · 主模型 DeepSeek

---

## 1. 背景与目标

本项目手搓一个 **ReAct（Reasoning + Acting）Agent Harness**，不依赖 LangChain 等框架，自行实现核心循环与 LLM 接入。核心目标有两个：

1. **统一 LLM 接入层**：屏蔽 DeepSeek / OpenAI / 各类 OpenAI 兼容网关之间的差异，Agent 循环只面向一个归一化接口。
2. **ReAct 主循环**：`Thought → Action → Observation → … → Final Answer` 的自主决策闭环，具备工具调用、流式输出、错误兜底、可观测（事件流）与可中止能力。

设计遵循四条原则：

- **分层解耦**：循环层与 LLM 接入层之间只保留一个消息转换边界，任何一层都可独立替换与测试。
- **厂商无关**：厂商差异用声明式配置消化，新增模型服务只需加一条配置。
- **可观测**：运行全过程以事件流形式对外发布，既用于展示轨迹，也用于后续评测。
- **克制**：只做核心循环必需的能力，不引入协议、插件、自动发现等复杂度。

---

## 2. 总体架构

两层解耦，各自可独立测试：

```
┌──────────────────────────────────────────────────────┐
│                 agent/  (ReAct 循环层)                 │
│  Agent(有状态壳) ── run_loop(纯循环) ── Tool/ToolResult │
│         │  事件流 AgentEvent / hooks                    │
└─────────┼─────────────────────────────────────────────┘
          │  只调用 chat_stream()，只读 LLMResponse
┌─────────▼─────────────────────────────────────────────┐
│                 llm/  (统一接入层)                     │
│  LLMProvider(ABC) ── OpenAICompatProvider ── AsyncOpenAI│
│  ProviderSpec / ProviderModelSpec 声明式注册表          │
└───────────────────────────────────────────────────────┘
```

**关键设计**：循环层**永不直接发 HTTP**、**永不感知厂商**。它通过 `Message.to_llm_message()` 把内部消息转成 OpenAI 风格的 `list[dict]`，交给 provider，收到归一化的 `LLMResponse`。换厂商 = 换注册表里的一条 `ProviderSpec`，代码零改动。

---

## 3. 统一 LLM 接入层（`llm/`）

### 3.1 归一化数据结构（`llm/types.py`）

```python
@dataclass
class ToolCallRequest:
    id: str
    name: str
    arguments: Any
    def to_openai_tool_call(self) -> dict: ...

@dataclass
class Usage:
    input_tokens: int
    output_tokens: int
    total_tokens: int | None = None
    cache_read_tokens: int | None = None

@dataclass
class LLMResponse:
    content: str | None
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    finish_reason: str = "stop"          # stop / length / tool_calls / error / aborted
    usage: Usage | None = None
    reasoning_content: str | None = None # DeepSeek 思维链
    # 精简错误字段（不抛异常，错误也返回 LLMResponse）
    error_kind: str | None = None        # timeout / connection / rate_limit / billing / ...
    error_status_code: int | None = None
    error_should_retry: bool | None = None

    @property
    def has_tool_calls(self) -> bool: ...
    def should_execute_tools(self) -> bool:
        # 只有 finish_reason ∈ {tool_calls, function_call, stop} 才执行
```

### 3.2 Provider 抽象（`llm/base.py`）

```python
class LLMProvider(ABC):
    def __init__(self, api_key, api_base, *, provider_name): ...

    @abstractmethod
    async def chat(self, messages, tools=None, model=None,
                   max_tokens=4096, temperature=0.7,
                   reasoning_effort=None, tool_choice=None) -> LLMResponse: ...

    async def chat_stream(self, messages, tools=None, model=None, ...,
                          on_content_delta=None,      # Callable[[str], Awaitable]
                          on_thinking_delta=None,
                          on_tool_call_delta=None) -> LLMResponse: ...

    async def chat_with_retry(self, ...) -> LLMResponse: ...        # 对 chat 加重试
    async def chat_stream_with_retry(self, ...) -> LLMResponse: ... # 对流式加重试

    @abstractmethod
    def get_default_model(self) -> str: ...
```

- **契约**：`chat*` 永不抛异常，失败编码进 `LLMResponse(finish_reason="error", error_*)`。
- `chat_stream` 默认回退到非流式（把整段 content 作为一次 delta），子类可覆写。
- **重试**（只保留必要的退避重试，不做持久重试与熔断）：
  - transient 判定：`429 / 5xx / timeout / connection / overloaded` → 重试，指数退避 `(1s, 2s, 4s)`。
  - **不重试**：`401/402/403`、`insufficient_quota`、`billing` 类（欠费重试无意义）。
  - 流式**已吐出内容后**出错不再重试（避免重复输出）。

### 3.3 声明式 Provider 注册表（`llm/registry.py`）

```python
@dataclass(frozen=True)
class ProviderModelSpec:
    id: str
    aliases: tuple[str, ...] = ()
    context_window: int | None = None
    max_output_tokens: int | None = None
    reasoning_efforts: tuple[str, ...] = ()
    default_reasoning_effort: str | None = None
    input_modalities: tuple[str, ...] = ("text",)

@dataclass(frozen=True)
class ProviderSpec:
    name: str
    keywords: tuple[str, ...]
    env_key: str                      # API key 环境变量名
    backend: str = "openai_compat"    # 本项目唯一后端
    default_api_base: str = ""
    thinking_style: str = ""          # 思维链开关注入方式
    builtin_models: tuple[ProviderModelSpec, ...] = ()
    reasoning_effort_remap: tuple[tuple[str, str], ...] = ()
    model_overrides: tuple[tuple[str, dict], ...] = ()

PROVIDERS = (
    ProviderSpec(
        name="deepseek",
        keywords=("deepseek",),
        env_key="DEEPSEEK_API_KEY",
        backend="openai_compat",
        default_api_base="https://api.deepseek.com",
        thinking_style="thinking_type",   # extra_body={"thinking":{"type":"enabled"/"disabled"}}
        builtin_models=(
            ProviderModelSpec(id="deepseek-chat", context_window=64_000,
                              max_output_tokens=8_192, reasoning_efforts=("none","low","high")),
            ProviderModelSpec(id="deepseek-reasoner", context_window=64_000,
                              max_output_tokens=8_192, reasoning_efforts=("none","low","high"),
                              default_reasoning_effort="high"),
        ),
    ),
    # 未来加 OpenAI / 硅基流动 / Qwen / vLLM 本地 等，只在这里加一条
)
```

**新增厂商 = 新增一条 `ProviderSpec`**，其余代码零改动——这就是「屏蔽厂商差异」的落点。

### 3.4 OpenAI 兼容后端（`llm/openai_compat.py`）

```python
class OpenAICompatProvider(LLMProvider):
    def __init__(self, api_key, api_base, default_model, *, spec, ...):
        # 懒加载 AsyncOpenAI(api_key=..., base_url=api_base)

    def _build_kwargs(self, messages, tools, model, max_tokens, temperature,
                      reasoning_effort, tool_choice) -> dict: ...
    def _parse(self, response) -> LLMResponse: ...          # 非流式解析
    class _ChatStreamAccumulator: ...                       # 流式累积(增量 tool_call 参数拼接)
```

**DeepSeek 专属处理**（针对其协议要求逐条处理）：
- `thinking_style="thinking_type"` → 注入 `extra_body={"thinking": {"type": "enabled"/"disabled"}}`。
- 历史 assistant 消息补 `reasoning_content=""`（DeepSeek 思维链模式要求，否则 400）。
- 非多模态模型强制把 content 收敛为字符串。
- 解析响应里的 `reasoning_content` 为思维链，`finish_reason` 归一化。

### 3.5 工厂（`llm/factory.py`）

```python
def get_provider(name: str, *, api_key=None, api_base=None, model=None) -> LLMProvider:
    # 从 PROVIDERS 找 spec → 读 env_key / 覆盖参数 → 构造 OpenAICompatProvider
```

---

## 4. ReAct 核心（`agent/`）

### 4.1 消息模型（`agent/messages.py`）

```python
class Role(Enum): SYSTEM, USER, ASSISTANT, TOOL

@dataclass
class Message:
    role: Role
    content: str | None = None
    tool_calls: list[ToolCallRequest] | None = None   # assistant 用
    reasoning_content: str | None = None               # assistant 思维链
    tool_call_id: str | None = None                    # tool 用
    tool_name: str | None = None
    is_error: bool = False
    stop_reason: str | None = None
    usage: Usage | None = None
    timestamp: float = field(default_factory=time.time)

    def to_llm_message(self) -> dict: ...   # 循环 ↔ 接入层 的唯一边界
```

### 4.2 工具模型（`agent/tools.py`）

```python
@dataclass
class ToolResult:
    content: str                          # 给模型看的文本
    details: Any = None                   # 给 UI/日志看的
    structured_content: Any = None        # 给程序看的（不回传模型）
    is_error: bool = False
    terminate: bool = False               # 本批执行完即停

class Tool:
    name: str
    label: str
    description: str
    parameters: type[BaseModel]           # pydantic 模型 → model_json_schema()
    execution_mode: str = "parallel"      # parallel / sequential
    async def execute(self, tool_call_id: str, params, on_update=None) -> ToolResult: ...
```

**参数校验**：用 pydantic 的 `model_json_schema()` 生成 JSON Schema 注入 prompt；执行前用 `parameters.model_validate(args)` 校验。

### 4.3 事件协议（`agent/events.py`）

```python
AgentEvent = (
    {"type": "agent_start"} | {"type": "agent_end", "messages": [...]} |
    {"type": "turn_start"} | {"type": "turn_end", "message", "tool_results"} |
    {"type": "message_start", "message"} | {"type": "message_update", "message"} |
    {"type": "message_end", "message"} |
    {"type": "tool_execution_start", "tool_call_id", "tool_name", "args"} |
    {"type": "tool_execution_update", "tool_call_id", "partial_result"} |
    {"type": "tool_execution_end", "tool_call_id", "result", "is_error", "duration_ms"}
)
```

事件流即「轨迹」，既是 UI/汇报的展示源，也是后续评测的数据源。

### 4.4 核心循环（`agent/loop.py`）

```python
async def run_loop(context, config, emit, provider) -> None:
    while True:
        emit(turn_start)
        # 1) 流式请求模型
        message = await stream_assistant_response(...)   # 逐 delta 发 message_update
        # 2) 硬退出：error / aborted
        if message.stop_reason in ("error", "aborted"): break
        # 3) 提取工具调用
        tool_calls = message.tool_calls
        if tool_calls:
            # 4) 截断兜底：length → 全部判失败（参数可能残缺，不执行）
            if message.stop_reason == "length":
                results = [fail(c) for c in tool_calls]
            else:
                results = await execute_tool_calls(tool_calls)  # 并行/串行
            # 5) 回填 observation
            for r in results: context.messages.append(r.to_tool_message())
        else:
            # 6) 无工具调用 → 结束（除非 finish_turn 要求 continue）
            decision = await finish_turn(...)
            if decision != "continue": break
    emit(agent_end)
```

工具执行子流程：
1. 查工具（找不到 → 错误结果）。
2. 参数校验失败 → 错误结果。
3. `before_tool_call` hook（可 block，用于权限）。
4. `execute(tool_call_id, params, on_update)`，捕获异常 → `is_error` 结果。
5. `after_tool_call` hook（可改写结果）。
6. 生成 tool 消息回填。

### 4.5 终止与兜底

- **正常终止**：无工具调用且 `finish_turn` 不要求继续 → 返回 Final Answer。
- **硬终止**：`stop_reason ∈ {error, aborted}`。
- **上限**：`max_steps` 到顶强制停。
- **截断**：`finish_reason == "length"` 时本批工具调用全部判失败（参数可能残缺）。
- **中止**：`Agent.abort()` 通过 `asyncio` 取消传播到循环与工具执行。

### 4.6 Hooks（`agent/hooks.py`，扩展点）

| Hook | 时机 | 用途 |
|---|---|---|
| `convert_to_llm(messages) -> list[dict]` | 每次请求前 | 内部消息 → LLM 消息 |
| `transform_context(messages) -> messages` | 请求前 | 上下文裁剪/注入 |
| `before_tool_call(ctx)` | 工具执行前 | 权限/拦截 |
| `after_tool_call(ctx)` | 工具执行后 | 改写结果 |
| `finish_turn(ctx) -> "continue" \| "end"` | 每轮结束 | 是否继续 |

---

## 5. 目录结构

```
swhy_react/
├── docs/design.md
├── pyproject.toml            # openai / pydantic / python-dotenv
├── .env.example              # DEEPSEEK_API_KEY / DEEPSEEK_BASE_URL / DEEPSEEK_MODEL
├── .gitignore
├── src/react_agent/
│   ├── llm/                  # 统一接入层
│   │   ├── types.py  base.py  registry.py  openai_compat.py  factory.py
│   ├── agent/                # ReAct 循环层
│   │   ├── messages.py  tools.py  events.py  loop.py  hooks.py  agent.py
│   ├── flow/                 # workflow 编排层（Node + Flow）
│   │   ├── node.py  nodes.py
│   ├── tools/                # 内置工具（极简四件套）
│   │   ├── filesystem.py     # read / write / edit
│   │   ├── shell.py          # bash
│   └── cli.py
└── examples/demo.py          # 可运行演示（逐步 trace）
```

---

## 6. workflow 编排层（`flow/`）

编排层的核心抽象是「节点 + 边」，整体关系可以用一条公式概括：
**workflow = node + node**、**agent = workflow + loop + tools**。

- **`Node`**：一个编排步骤，核心方法 `exec(payload) -> (action, next_payload)`，返回的 `action` 决定下一个节点（支持分支）；自带 `max_retries` / `wait` 重试。
- **`Flow`**：编排器，持有起始节点，按 `action` 链式执行直到没有后继。
- 链式语法：`node - "action" >> next` 表示「node 返回 action 时跳转到 next」（运算符重载）。
- 内置节点：`LLMNode`（一次模型调用）、`ToolNode`（调用一个工具）、`AgentNode`（跑一次完整 ReAct 循环）。
- 本项目用 **async** 版（`async def exec`），与全项目异步风格一致。
- **设计决策（为何不是完整 DAG）**：Node+Flow 保留了「分支 + 重试」，砍掉了「并行/join」——后者是复杂度的主要来源。我们的编排是串行多步，分支已够用；将来需要并行可在 Flow 上加 `parallel` 模式，属增量扩展、无需重构。

## 7. 分阶段实施与验证

- **阶段一**：`llm/` 接入层，`chat_stream` 能出 DeepSeek 流式回答。
- **阶段二**：`agent/` 循环层，`run_loop` 跑通；用 `FakeProvider`（脚本化返回预设 tool_call/回答）做**不花 API 的确定性单测**。
- **阶段三**：`tools/` 内置工具 + `examples/demo.py`，跑「读文件 → 写文件 → 执行命令」多步任务。
- **阶段四（后续）**：评测——事件流回放统计成功率/步数/token。

**验证**：
1. `DEEPSEEK_API_KEY` 就绪后 `python examples/demo.py` 跑通多步任务，看到完整 Thought→ToolCall→Observation 轨迹与 Final Answer。
2. `FakeProvider` 单测断言：工具正确调用、结果回填、`length` 截断判失败、error 硬退出、`max_steps` 终止。
3. 换 `base_url` 指向另一 OpenAI 兼容网关，仅改配置跑通，证明接入层屏蔽了厂商差异。

---

## 8. 设计取舍

| 决策 | 原因 |
|---|---|
| 只保留一个 OpenAI 兼容后端 | 绝大多数模型服务都提供该协议，新厂商只需加配置 |
| 重试只区分「暂时性」与「不可重试」 | 覆盖绝大多数故障；欠费、认证类重试无意义 |
| 循环只保留必要能力 | 交互式消息队列、上下文压缩等会稀释核心决策逻辑 |
| 编排层保留分支与重试、不做并行 | 串行多步已够用；并行是复杂度主要来源，可后续增量扩展 |
| 工具显式注册，不做自动发现 | 简单可控；自动发现与插件属于后续扩展 |
| 内置工具只保留 read / write / edit / bash | 四者能力正交，可组合出绝大多数任务；工具越少，选择越稳定 |
