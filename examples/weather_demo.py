"""真实场景演示：查询明天的天气并给出出行建议。

这个示例演示 agent 如何用现有的四个基础工具（重点是 bash）
自主完成一个「正常」的日常任务：
用 curl 访问公开天气接口（wttr.in / open-meteo，均无需 API key），
再自行编写 Python 脚本解析数据，最后给出建议。

用法（项目根目录）：
    python examples/weather_demo.py
    python examples/weather_demo.py 上海
"""
from __future__ import annotations

import asyncio
import sys

from react_agent.cli import run


def main() -> None:
    # Windows 控制台默认 GBK，输出 emoji 前先切成 UTF-8
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    city = sys.argv[1] if len(sys.argv) > 1 else "北京"
    task = f"帮我查一下{city}明天的天气，并给出出行建议"
    asyncio.run(run(task))


if __name__ == "__main__":
    main()
