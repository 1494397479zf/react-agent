"""react_agent —— 手搓的 ReAct Agent Harness。

分层：
- ``react_agent.llm``    统一 LLM 接入层（屏蔽厂商差异）
- ``react_agent.agent``  ReAct 主循环层
- ``react_agent.tools``  内置演示工具
"""

__version__ = "0.1.0"
