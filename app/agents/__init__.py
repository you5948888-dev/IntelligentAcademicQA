"""智能体模块。

提供多智能体架构：
- 智能体基类（BaseAgent）
- 问答智能体（QAAgent）
- 文档分析智能体（DocAnalyzerAgent）
- 推荐智能体（RecommenderAgent）
- 审核智能体（ReviewerAgent）
- 智能体协调器（AgentCoordinator）
"""

from .base_agent import BaseAgent, AgentRole, QAAgent, DocAnalyzerAgent, RecommenderAgent, ReviewerAgent
from .coordinator import AgentCoordinator, get_coordinator

__all__ = [
    "BaseAgent",
    "AgentRole",
    "QAAgent",
    "DocAnalyzerAgent",
    "RecommenderAgent",
    "ReviewerAgent",
    "AgentCoordinator",
    "get_coordinator",
]
