"""智能体模块。

提供多智能体架构：
- 智能体基类（BaseAgent）
- 问答智能体（QAAgent）
- 文档分析智能体（DocAnalyzerAgent）
- 推荐智能体（RecommenderAgent）
- 审核智能体（ReviewerAgent）
- 智能体协调器（AgentCoordinator）：路由 + 顺序协作
- 智能体路由器（AgentRouter）
- Function Calling智能体（FunctionCallingAgent）
- 任务编排器（TaskOrchestrator）：依赖图分层并行编排
"""

from .base_agent import (
    AgentRole,
    BaseAgent,
    DocAnalyzerAgent,
    QAAgent,
    RecommenderAgent,
    ReviewerAgent,
)
from .collaboration import (
    ParallelExecutor,
    SubTask,
    TaskOrchestrator,
    TaskPlan,
    TaskPlanner,
    TaskStatus,
    orchestrate_agents,
)
from .coordinator import AgentCoordinator, get_coordinator
from .function_calling_agent import FunctionCallingAgent, run_function_calling_agent
from .router import AgentRouter

__all__ = [
    "BaseAgent",
    "AgentRole",
    "QAAgent",
    "DocAnalyzerAgent",
    "RecommenderAgent",
    "ReviewerAgent",
    "AgentCoordinator",
    "get_coordinator",
    "AgentRouter",
    "FunctionCallingAgent",
    "run_function_calling_agent",
    "TaskOrchestrator",
    "TaskPlanner",
    "ParallelExecutor",
    "TaskPlan",
    "SubTask",
    "TaskStatus",
    "orchestrate_agents",
]
