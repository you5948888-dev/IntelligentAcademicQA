"""智能体协作模块。

实现多智能体协作：
- 任务分解
- 并行执行
- 结果聚合
"""

import asyncio
from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass
from enum import Enum

from ..core import get_logger

logger = get_logger(__name__)


class TaskStatus(str, Enum):
    """任务状态。"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class SubTask:
    """子任务。"""
    id: str
    name: str
    agent_type: str
    input_data: Dict[str, Any]
    status: TaskStatus = TaskStatus.PENDING
    result: Any = None
    error: Optional[str] = None


@dataclass
class TaskPlan:
    """任务计划。"""
    id: str
    description: str
    subtasks: List[SubTask]
    dependencies: Dict[str, List[str]] = None  # task_id -> [dependency_ids]
    
    def __post_init__(self):
        if self.dependencies is None:
            self.dependencies = {}


class TaskPlanner:
    """任务规划器。
    
    将复杂任务分解为子任务。
    """
    
    def __init__(self):
        """初始化任务规划器。"""
        self.logger = get_logger("agent.planner")
    
    def plan(self, task_description: str) -> TaskPlan:
        """规划任务。
        
        Args:
            task_description: 任务描述
            
        Returns:
            任务计划
        """
        import uuid
        plan_id = f"plan_{uuid.uuid4().hex[:8]}"
        
        # 分析任务类型
        task_type = self._analyze_task_type(task_description)
        
        # 根据任务类型生成子任务
        subtasks = self._generate_subtasks(task_type, task_description)
        
        # 生成依赖关系
        dependencies = self._generate_dependencies(subtasks)
        
        return TaskPlan(
            id=plan_id,
            description=task_description,
            subtasks=subtasks,
            dependencies=dependencies,
        )
    
    def _analyze_task_type(self, description: str) -> str:
        """分析任务类型。"""
        description_lower = description.lower()
        
        if any(word in description_lower for word in ["对比", "比较", "区别"]):
            return "comparison"
        elif any(word in description_lower for word in ["总结", "摘要", "概括"]):
            return "summarization"
        elif any(word in description_lower for word in ["推荐", "建议"]):
            return "recommendation"
        elif any(word in description_lower for word in ["分析", "研究"]):
            return "analysis"
        else:
            return "qa"
    
    def _generate_subtasks(self, task_type: str, description: str) -> List[SubTask]:
        """生成子任务。"""
        import uuid
        
        subtasks = []
        
        if task_type == "comparison":
            # 对比任务：检索 + 分析 + 生成
            subtasks = [
                SubTask(
                    id=f"task_{uuid.uuid4().hex[:8]}",
                    name="检索信息",
                    agent_type="qa",
                    input_data={"query": description},
                ),
                SubTask(
                    id=f"task_{uuid.uuid4().hex[:8]}",
                    name="分析对比",
                    agent_type="analyzer",
                    input_data={"type": "comparison"},
                ),
                SubTask(
                    id=f"task_{uuid.uuid4().hex[:8]}",
                    name="生成答案",
                    agent_type="qa",
                    input_data={"type": "generate"},
                ),
            ]
        elif task_type == "recommendation":
            # 推荐任务：检索 + 推荐
            subtasks = [
                SubTask(
                    id=f"task_{uuid.uuid4().hex[:8]}",
                    name="检索信息",
                    agent_type="qa",
                    input_data={"query": description},
                ),
                SubTask(
                    id=f"task_{uuid.uuid4().hex[:8]}",
                    name="生成推荐",
                    agent_type="recommender",
                    input_data={"type": "recommend"},
                ),
            ]
        else:
            # 默认：单任务
            subtasks = [
                SubTask(
                    id=f"task_{uuid.uuid4().hex[:8]}",
                    name="回答问题",
                    agent_type="qa",
                    input_data={"query": description},
                ),
            ]
        
        return subtasks
    
    def _generate_dependencies(self, subtasks: List[SubTask]) -> Dict[str, List[str]]:
        """生成依赖关系。"""
        dependencies = {}
        
        # 简单的线性依赖
        for i in range(1, len(subtasks)):
            dependencies[subtasks[i].id] = [subtasks[i-1].id]
        
        return dependencies


class ParallelExecutor:
    """并行执行器。
    
    支持并行执行多个子任务。
    """
    
    def __init__(self):
        """初始化并行执行器。"""
        self.logger = get_logger("agent.executor")
    
    async def execute(
        self,
        plan: TaskPlan,
        agent_factory: Callable,
    ) -> Dict[str, Any]:
        """执行任务计划。
        
        Args:
            plan: 任务计划
            agent_factory: 智能体工厂函数
            
        Returns:
            执行结果
        """
        self.logger.info(f"执行任务计划: {plan.id}")
        
        results = {}
        
        # 按拓扑排序执行
        execution_order = self._topological_sort(plan)
        
        for batch in execution_order:
            # 同一批次可以并行执行
            tasks = []
            for task_id in batch:
                task = next(t for t in plan.subtasks if t.id == task_id)
                tasks.append(self._execute_task(task, agent_factory, results))
            
            # 并行执行
            batch_results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # 收集结果
            for task_id, result in zip(batch, batch_results):
                if isinstance(result, Exception):
                    self.logger.error(f"任务失败: {task_id}, 错误: {result}")
                    results[task_id] = {"status": "error", "error": str(result)}
                else:
                    results[task_id] = result
        
        # 聚合结果
        final_result = self._aggregate_results(plan, results)
        
        return final_result
    
    async def _execute_task(
        self,
        task: SubTask,
        agent_factory: Callable,
        previous_results: Dict[str, Any],
    ) -> Any:
        """执行单个任务。"""
        self.logger.info(f"执行任务: {task.name}")
        
        task.status = TaskStatus.RUNNING
        
        try:
            # 获取依赖结果
            dependency_results = {}
            for dep_id in previous_results:
                dependency_results[dep_id] = previous_results[dep_id]
            
            # 执行任务
            agent = agent_factory(task.agent_type)
            result = await agent.process(task.input_data, dependency_results)
            
            task.status = TaskStatus.COMPLETED
            task.result = result
            
            return result
        except Exception as e:
            task.status = TaskStatus.FAILED
            task.error = str(e)
            raise
    
    def _topological_sort(self, plan: TaskPlan) -> List[List[str]]:
        """拓扑排序，返回可并行执行的批次。"""
        # 简化实现：返回单个批次
        return [[task.id for task in plan.subtasks]]
    
    def _aggregate_results(self, plan: TaskPlan, results: Dict[str, Any]) -> Dict[str, Any]:
        """聚合结果。"""
        # 取最后一个任务的结果作为最终结果
        last_task = plan.subtasks[-1]
        final_result = results.get(last_task.id, {})
        
        return {
            "plan_id": plan.id,
            "description": plan.description,
            "final_result": final_result,
            "all_results": results,
        }


class AgentCoordinator:
    """智能体协调器。
    
    协调多个智能体协作完成任务。
    """
    
    def __init__(self):
        """初始化协调器。"""
        self.planner = TaskPlanner()
        self.executor = ParallelExecutor()
        self.logger = get_logger("agent.coordinator")
    
    async def coordinate(
        self,
        task_description: str,
        agent_factory: Callable,
    ) -> Dict[str, Any]:
        """协调任务执行。
        
        Args:
            task_description: 任务描述
            agent_factory: 智能体工厂函数
            
        Returns:
            执行结果
        """
        self.logger.info(f"协调任务: {task_description[:50]}...")
        
        # 1. 规划任务
        plan = self.planner.plan(task_description)
        self.logger.info(f"任务计划: {len(plan.subtasks)} 个子任务")
        
        # 2. 执行任务
        result = await self.executor.execute(plan, agent_factory)
        
        return result


# 便捷函数
async def coordinate_agents(
    task_description: str,
    agent_factory: Callable,
) -> Dict[str, Any]:
    """协调智能体执行任务。"""
    coordinator = AgentCoordinator()
    return await coordinator.coordinate(task_description, agent_factory)
