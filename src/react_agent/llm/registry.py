"""声明式 Provider 注册表。

新增厂商 = 新增一条 ``ProviderSpec``，其余代码零改动——这就是「屏蔽厂商差异」的落点。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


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
    env_key: str
    backend: str = "openai_compat"
    default_api_base: str = ""
    thinking_style: str = ""  # 思维链开关如何注入 extra_body
    builtin_models: tuple[ProviderModelSpec, ...] = ()
    reasoning_effort_remap: tuple[tuple[str, str], ...] = ()
    model_overrides: tuple[tuple[str, dict[str, Any]], ...] = ()

    def find_model(self, model: str) -> ProviderModelSpec | None:
        m = model.lower()
        for entry in self.builtin_models:
            if m == entry.id or m in entry.aliases:
                return entry
        return None


PROVIDERS: tuple[ProviderSpec, ...] = (
    ProviderSpec(
        name="deepseek",
        keywords=("deepseek",),
        env_key="DEEPSEEK_API_KEY",
        default_api_base="https://api.deepseek.com",
        thinking_style="thinking_type",  # extra_body={"thinking": {"type": "enabled"/"disabled"}}
        builtin_models=(
            # 便宜、够用的主力模型（默认）
            ProviderModelSpec(
                id="deepseek-v4-flash",
                aliases=("deepseek-flash",),
                context_window=1_000_000,
                max_output_tokens=393_216,
                reasoning_efforts=("none", "low", "high", "max"),
                default_reasoning_effort="high",
            ),
            # 更强（也更慢更贵）的推理模型
            ProviderModelSpec(
                id="deepseek-v4-pro",
                aliases=("deepseek-pro", "deepseek-chat", "deepseek-reasoner"),
                context_window=1_000_000,
                max_output_tokens=393_216,
                reasoning_efforts=("none", "low", "high", "max"),
                default_reasoning_effort="high",
            ),
        ),
    ),
    # 未来加 OpenAI / 硅基流动 / Qwen / vLLM 本地 等，只在这里加一条
)

PROVIDER_BY_NAME: dict[str, ProviderSpec] = {p.name: p for p in PROVIDERS}


def get_spec(name: str) -> ProviderSpec | None:
    return PROVIDER_BY_NAME.get(name)
