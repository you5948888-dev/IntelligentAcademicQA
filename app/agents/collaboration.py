"""智能体协作模块。

实现多智能体协作：
- 任务分解
- 依赖驱动的分层并行执行
- 结果聚合
"""

import asyncio
import inspect
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Callable, Dict, List

from ..core import get_logger
from .base_agent import AgentRole

logger = get_logger(__name__)


class TaskStatus(StrEnum):
    """任务状态。"""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


def _new_id() -> str:
    """生成子任务 ID。"""
    return f"task_{uuid.uuid4().hex[:8]}"


@dataclass
class SubTask:
    """子任务。"""

    id: str
    name: str
    agent_type: str
    input_data: Dict[str, Any]
    status: TaskStatus = TaskStatus.PENDING
    result: Any = None
    error: str | None = None


@dataclass
class TaskPlan:
    """任务计划。"""

    id: str
    description: str
    subtasks: List[SubTask]
    dependencies: Dict[str, List[str]] = field(default_factory=dict)  # task_id -> [dependency_ids]


class TaskPlanner:
    """任务规划器。

    将复杂任务分解为子任务。
    """

    def __init__(self):
        """初始化任务规划器。"""
        self.logger = get_logger("agent.planner")

    def plan(self, task_description: str, context: Dict[str, Any] | None = None) -> TaskPlan:
        """规划任务。

        Args:
            task_description: 任务描述
            context: 共享上下文（如 retrieval_context / sources / conversation_id），
                会作为种子注入每个子任务的 input_data，使各节点都能拿到检索证据。

        Returns:
            任务计划
        """
        plan_id = f"plan_{uuid.uuid4().hex[:8]}"

        # 分析任务类型
        task_type = self._analyze_task_type(task_description)

        # 根据任务类型生成子任务
        subtasks = self._generate_subtasks(task_type, task_description, context)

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

    def _generate_subtasks(
        self,
        task_type: str,
        description: str,
        context: Dict[str, Any] | None = None,
    ) -> List[SubTask]:
        """生成子任务（agent_type 必须是合法的 AgentRole 取值）。

        context 作为种子合并进每个子任务，任务自身声明的键（query/stage/type）
        优先级更高，避免被外部上下文覆盖。
        """

        def payload(**overrides: Any) -> Dict[str, Any]:
            return {**(context or {}), **overrides}

        retrieve = SubTask(
            id=_new_id(),
            name="检索信息",
            agent_type=AgentRole.QA.value,
            input_data=payload(query=description, stage="retrieve"),
        )

        if task_type == "comparison":
            # 对比任务：检索 → 对比分析 → 生成答案
            return [
                retrieve,
                SubTask(
                    id=_new_id(),
                    name="分析对比",
                    agent_type=AgentRole.DOC_ANALYZER.value,
                    input_data=payload(type="comparison", query=description),
                ),
                SubTask(
                    id=_new_id(),
                    name="生成答案",
                    agent_type=AgentRole.QA.value,
                    input_data=payload(query=description, stage="generate"),
                ),
            ]

        if task_type in ("summarization", "analysis"):
            # 摘要/分析任务：检索 → 文档分析
            return [
                retrieve,
                SubTask(
                    id=_new_id(),
                    name="文档分析",
                    agent_type=AgentRole.DOC_ANALYZER.value,
                    input_data=payload(type=task_type, query=description),
                ),
            ]

        if task_type == "recommendation":
            # 推荐任务：检索 → 生成推荐
            return [
                retrieve,
                SubTask(
                    id=_new_id(),
                    name="生成推荐",
                    agent_type=AgentRole.RECOMMENDER.value,
                    input_data=payload(type="recommend", query=description),
                ),
            ]

        # 默认：单任务
        return [retrieve]

    def _generate_dependencies(self, subtasks: List[SubTask]) -> Dict[str, List[str]]:
        """生成依赖关系（线性流水线）。"""
        dependencies = {}

        for i in range(1, len(subtasks)):
            dependencies[subtasks[i].id] = [subtasks[i - 1].id]

        return dependencies


class ParallelExecutor:
    """并行执行器。

    按依赖分层：同一层内的子任务并发执行，层与层之间串行。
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
            agent_factory: 智能体工厂函数，签名 (agent_type) -> BaseAgent

        Returns:
            执行结果
        """
        self.logger.info(f"执行任务计划: {plan.id}")

        results: Dict[str, Any] = {}
        by_id = {task.id: task for task in plan.subtasks}

        for batch in self._topological_sort(plan):
            # 同一批次无相互依赖，可并行执行
            tasks = [
                self._execute_task(
                    by_id[task_id],
                    agent_factory,
                    {dep: results.get(dep) for dep in plan.dependencies.get(task_id, [])},
                )
                for task_id in batch
            ]

            batch_results = await asyncio.gather(*tasks, return_exceptions=True)

            # 收集结果
            for task_id, result in zip(batch, batch_results, strict=False):
                if isinstance(result, Exception):
                    self.logger.error(f"任务失败: {task_id}, 错误: {result}")
                    results[task_id] = {"status": "error", "error": str(result)}
                else:
                    results[task_id] = result

        # 聚合结果
        return self._aggregate_results(plan, results)

    async def _execute_task(
        self,
        task: SubTask,
        agent_factory: Callable,
        dependency_results: Dict[str, Any],
    ) -> Any:
        """执行单个任务。

        仅注入该任务声明的依赖结果；依赖失败时跳过执行，避免基于坏数据继续推理。
        """
        self.logger.info(f"执行任务: {task.name}")

        failed_deps = [
            dep_id
            for dep_id, dep_result in dependency_results.items()
            if isinstance(dep_result, dict) and dep_result.get("status") == "error"
        ]
        if failed_deps:
            task.status = TaskStatus.FAILED
            task.error = f"依赖任务失败: {', '.join(failed_deps)}"
            self.logger.warning(f"跳过任务: {task.name}, {task.error}")
            return {"status": "error", "error": task.error}

        task.status = TaskStatus.RUNNING

        try:
            payload = dict(task.input_data)
            payload["dependency_results"] = dependency_results

            agent = agent_factory(task.agent_type)
            result = agent.process(payload)
            # 兼容同步 / 异步智能体
            if inspect.isawaitable(result):
                result = await result

            task.status = TaskStatus.COMPLETED
            task.result = result

            return result
        except Exception as e:
            task.status = TaskStatus.FAILED
            task.error = str(e)
            raise

    def _topological_sort(self, plan: TaskPlan) -> List[List[str]]:
        """Kahn 拓扑排序，返回可并行执行的批次。

        Raises:
            ValueError: 依赖图中存在环。
        """
        task_ids = [task.id for task in plan.subtasks]
        known = set(task_ids)
        # 忽略指向未知任务的悬空依赖，避免编排被脏数据卡死。
        deps = {
            task_id: [d for d in plan.dependencies.get(task_id, []) if d in known]
            for task_id in task_ids
        }

        dependents: Dict[str, List[str]] = {task_id: [] for task_id in task_ids}
        indegree: Dict[str, int] = {}
        for task_id in task_ids:
            indegree[task_id] = len(deps[task_id])
            for dep in deps[task_id]:
                dependents[dep].append(task_id)

        batches: List[List[str]] = []
        ready = [task_id for task_id in task_ids if indegree[task_id] == 0]
        resolved = 0

        while ready:
            batches.append(list(ready))
            next_ready = []
            for task_id in ready:
                resolved += 1
                for child in dependents[task_id]:
                    indegree[child] -= 1
                    if indegree[child] == 0:
                        next_ready.append(child)
            ready = next_ready

        if resolved != len(task_ids):
            raise ValueError("任务依赖存在环，无法编排执行")

        return batches

    def _aggregate_results(self, plan: TaskPlan, results: Dict[str, Any]) -> Dict[str, Any]:
        """聚合结果：取汇聚节点（无后继任务）作为整条链路的最终产出。"""
        # 子任务元数据随结果一并返回，便于上层/前端展示“这次的编排图长什么样”。
        subtask_meta = [
            {
                "id": task.id,
                "name": task.name,
                "agent_type": task.agent_type,
                "status": task.status.value,
            }
            for task in plan.subtasks
        ]

        if not plan.subtasks:
            return {
                "plan_id": plan.id,
                "description": plan.description,
                "final_task": None,
                "final_result": None,
                "subtasks": subtask_meta,
                "all_results": results,
            }

        has_dependent = set()
        for dep_ids in plan.dependencies.values():
            has_dependent.update(dep_ids)

        sinks = [task.id for task in plan.subtasks if task.id not in has_dependent]
        final_task_id = sinks[-1] if sinks else plan.subtasks[-1].id

        return {
            "plan_id": plan.id,
            "description": plan.description,
            "final_task": final_task_id,
            "final_result": results.get(final_task_id),
            "subtasks": subtask_meta,
            "all_results": results,
        }


class TaskOrchestrator:
    """任务编排器。

    协调多个智能体按依赖图协作完成任务。

    使用示例：
        orchestrator = TaskOrchestrator()
        result = await orchestrator.orchestrate("对比人工智能和计算机专业", agent_factory)
    """

    def __init__(self):
        """初始化编排器。"""
        self.planner = TaskPlanner()
        self.executor = ParallelExecutor()
        self.logger = get_logger("agent.orchestrator")

    async def orchestrate(
        self,
        task_description: str,
        agent_factory: Callable,
        context: Dict[str, Any] | None = None,
    ) -> Dict[str, Any]:
        """编排任务执行。

        Args:
            task_description: 任务描述
            agent_factory: 智能体工厂函数
            context: 共享上下文，作为种子注入每个子任务

        Returns:
            执行结果
        """
        self.logger.info(f"编排任务: {task_description[:50]}...")

        # 1. 规划任务
        plan = self.planner.plan(task_description, context)
        self.logger.info(f"任务计划: {len(plan.subtasks)} 个子任务")

        # 2. 执行任务
        result = await self.executor.execute(plan, agent_factory)

        return result


# 便捷函数
async def orchestrate_agents(
    task_description: str,
    agent_factory: Callable,
    context: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """编排智能体执行任务。"""
    orchestrator = TaskOrchestrator()
    return await orchestrator.orchestrate(task_description, agent_factory, context)
