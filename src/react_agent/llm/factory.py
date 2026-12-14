"""工厂函数：根据 provider 名称，从注册表构造后端实例。

上层只需要 `get_provider("deepseek")` 就拿到一个能用的后端，
具体用哪个 API key / base_url / 模型，由这里统一从环境变量解析。
"""
from __future__ import annotations

import os

from dotenv import load_dotenv

from .base import LLMProvider
from .openai_compat import OpenAICompatProvider
from .registry import get_spec


def get_provider(
    name: str,
    *,
    api_key: str | None = None,
    api_base: str | None = None,
    model: str | None = None,
) -> LLMProvider:
    """根据 provider 名称（如 ``"deepseek"``）构造后端实例。

    参数解析优先级（后面的覆盖前面的）：
    1. 显式传入的 ``api_key`` / ``api_base`` / ``model``
    2. 环境变量：``<NAME>_API_KEY`` / ``<NAME>_BASE_URL`` / ``<NAME>_MODEL``
       （例如 ``DEEPSEEK_API_KEY`` / ``DEEPSEEK_BASE_URL`` / ``DEEPSEEK_MODEL``）
    3. 注册表里该 provider 的默认值（``spec.default_api_base``、首个内置模型）
    """
    # 自动加载项目根目录的 .env（幂等：重复调用无副作用）
    load_dotenv()

    spec = get_spec(name)
    if spec is None:
        available = ", ".join(sorted(p.name for p in _all_specs()))
        raise ValueError(f"未知的 provider: {name!r}，可选: {available}")

    # 环境变量名统一用大写 provider 名拼后缀，例如 DEEPSEEK_API_KEY
    env_prefix = name.upper()
    key = api_key or os.environ.get(spec.env_key)
    base = api_base or os.environ.get(f"{env_prefix}_BASE_URL") or spec.default_api_base

    # 模型：显式 > 环境变量 > 注册表首个内置模型
    default_model = model or os.environ.get(f"{env_prefix}_MODEL")
    if default_model is None:
        default_model = spec.builtin_models[0].id if spec.builtin_models else name

    return OpenAICompatProvider(
        api_key=key,
        api_base=base,
        default_model=default_model,
        spec=spec,
        provider_name=name,
    )


def _all_specs():
    """返回全部已注册的 provider 规格（供错误提示使用）。"""
    # 延迟导入，避免循环依赖
    from .registry import PROVIDERS

    return PROVIDERS
