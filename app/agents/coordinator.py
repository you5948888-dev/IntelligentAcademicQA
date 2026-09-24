"""智能体协调器。

协调多个智能体协同工作：
- 智能体注册
- 任务分发
- 结果聚合
- 路由判断
"""

from typing import Any, Dict, List, Optional

from ..core import ErrorCode, ExceptionFactory, get_logger
from .base_agent import (
    BaseAgent,
    DocAnalyzerAgent,
    QAAgent,
    RecommenderAgent,
    ReviewerAgent,
)

logger = get_logger(__name__)


class AgentCoordinator:
    """智能体协调器。

    使用示例：
        # 初始化协调器
        coordinator = AgentCoordinator()

        # 注册智能体
        coordinator.register_agent(QAAgent())

        # 处理请求（带路由）
        result = coordinator.process_with_routing(query, context)
    """

    _instance: Optional["AgentCoordinator"] = None
    _agents: Dict[str, BaseAgent] = {}
    _initialized: bool = False

    def __new__(cls):
        """单例模式。"""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @classmethod
    def initialize(cls) -> None:
        """初始化协调器。"""
        if cls._initialized:
            return

        # 注册默认智能体
        cls.register_agent(QAAgent())
        cls.register_agent(DocAnalyzerAgent())
        cls.register_agent(RecommenderAgent())
        cls.register_agent(ReviewerAgent())

        cls._initialized = True
        logger.info("智能体协调器初始化完成")

    @classmethod
    def register_agent(cls, agent: BaseAgent) -> None:
        """注册智能体。

        Args:
            agent: 智能体实例
        """
        cls._agents[agent.role.value] = agent
        logger.info(f"注册智能体: {agent.name} ({agent.role.value})")

    @classmethod
    def get_agent(cls, role: str) -> BaseAgent | None:
        """获取智能体。

        Args:
            role: 智能体角色

        Returns:
            智能体实例
        """
        return cls._agents.get(role)

    @classmethod
    def process(cls, role: str, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """处理请求。

        Args:
            role: 智能体角色
            input_data: 输入数据

        Returns:
            处理结果
        """
        if not cls._initialized:
            cls.initialize()

        agent = cls.get_agent(role)
        if agent is None:
            raise ExceptionFactory.not_found(
                f"智能体不存在: {role}",
                ErrorCode.NOT_FOUND,
            )

        try:
            result = agent.process(input_data)
            return result
        except Exception as e:
            logger.error(f"智能体处理失败: {e}")
            raise ExceptionFactory.wrap_exception(e) from e

    @classmethod
    def process_with_routing(cls, query: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """根据路由决定处理方式。

        Args:
            query: 用户问题
            context: 上下文信息

        Returns:
            处理结果
        """
        from .router import AgentRouter

        # 判断是否使用多智能体
        if AgentRouter.should_use_agents(query):
            logger.info("使用多智能体流程")
            return cls.process_complex(query, context)
        else:
            logger.info("使用简单RAG流程")
            return cls.process_simple(query, context)

    @classmethod
    def process_simple(cls, query: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """简单流程：只用QA智能体。

        Args:
            query: 用户问题
            context: 上下文信息

        Returns:
            处理结果
        """
        result = cls.process("qa", {"query": query, **context})
        result["mode"] = "simple"
        return result

    @classmethod
    def process_complex(cls, query: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """复杂流程：多智能体协作。

        流程：
        1. QA智能体生成回答
        2. 审核智能体验证质量（如果启用）
        3. 推荐智能体生成推荐（如果启用）

        Args:
            query: 用户问题
            context: 上下文信息

        Returns:
            处理结果
        """
        from .router import AgentRouter

        enabled_agents = AgentRouter.get_enabled_agents()
        results = {
            "mode": "multi_agent",
            "enabled_agents": enabled_agents,
        }

        # 1. QA智能体生成回答（必选）
        qa_result = cls.process("qa", {"query": query, **context})
        results["qa"] = qa_result
        results["answer"] = qa_result.get("answer", "")

        # 2. 审核智能体（如果启用）
        if "reviewer" in enabled_agents and qa_result.get("status") == "success":
            try:
                review_result = cls.process(
                    "reviewer",
                    {
                        "answer": qa_result.get("answer", ""),
                        "context": context.get("retrieval_context", ""),
                        "query": query,
                    },
                )
                results["review"] = review_result

                # 检查审核结果
                review = review_result.get("review", {})
                if review.get("is_valid") is False:
                    results["need_regenerate"] = True
                    results["review_suggestions"] = review.get("suggestions", [])
                    logger.warning(f"审核未通过: {review.get('suggestions', [])}")
                else:
                    results["confidence"] = review.get("confidence", 0.8)
            except Exception as e:
                logger.error(f"审核智能体失败: {e}")
                # 审核失败不影响返回结果
                results["review"] = {"status": "error", "error": str(e)}

        # 3. 推荐智能体（如果启用）
        if "recommender" in enabled_agents:
            try:
                recommend_result = cls.process(
                    "recommender",
                    {
                        "query": query,
                        "context": context,
                        "history": context.get("history", []),
                    },
                )
                results["recommendations"] = recommend_result.get("recommendations", [])
            except Exception as e:
                logger.error(f"推荐智能体失败: {e}")
                results["recommendations"] = []

        return results

    @classmethod
    async def process_orchestrated(cls, query: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """编排流程：把问题拆成依赖图，由多个智能体分层并行协作完成。

        与 process_complex 的差别：执行顺序不再硬编码，而是由 TaskPlanner 依据问题类型
        生成子任务依赖图。结果结构与 process_complex 保持同构（都提供 mode / answer），
        主问答链路可以无差别消费，并额外附带 plan / execution 便于调试与答辩演示。

        Args:
            query: 用户问题
            context: 上下文信息（含 retrieval_context / sources / conversation_id）

        Returns:
            处理结果，mode="orchestrate"
        """
        from .collaboration import orchestrate_agents
        from .router import AgentRouter

        if not cls._initialized:
            cls.initialize()

        execution = await orchestrate_agents(query, cls.get_agent, context=context)

        results: Dict[str, Any] = {
            "mode": "orchestrate",
            "orchestration": "dag",
            "enabled_agents": AgentRouter.get_enabled_agents(),
            "plan": {
                "plan_id": execution.get("plan_id"),
                "description": execution.get("description"),
                "final_task": execution.get("final_task"),
                "subtasks": execution.get("subtasks", []),
            },
            "execution": execution.get("all_results", {}),
        }

        final_result = execution.get("final_result")
        results["final_result"] = final_result if isinstance(final_result, dict) else {}
        results["answer"] = cls._pick_orchestrated_answer(execution, context)

        return results

    @classmethod
    def _pick_orchestrated_answer(cls, execution: Dict[str, Any], context: Dict[str, Any]) -> str:
        """从编排结果里取出最终答案。

        汇聚节点不一定是生成型智能体（单任务检索、摘要、推荐链路的汇聚节点都不产生
        answer），因此按 汇聚节点 → 其余子任务（倒序）→ 用检索证据补一次生成 依次兜底，
        保证走编排模式时主问答链路依然有正文可返回。
        """
        candidates: List[Any] = [execution.get("final_result")]
        candidates.extend(reversed(list((execution.get("all_results") or {}).values())))

        for result in candidates:
            if isinstance(result, dict):
                answer = result.get("answer")
                if isinstance(answer, str) and answer.strip():
                    return answer.strip()

        retrieval_context = context.get("retrieval_context", "") or ""
        if not retrieval_context.strip():
            return ""

        try:
            fallback = cls.process(
                "qa",
                {
                    "query": execution.get("description", ""),
                    "retrieval_context": retrieval_context,
                    "sources": context.get("sources", []),
                },
            )
        except Exception as exc:
            # 兜底生成也失败时返回空正文，由上层决定是否回退到纯 RAG 生成。
            logger.warning(f"编排兜底生成失败: {exc}")
            return ""

        answer = fallback.get("answer", "")
        return answer.strip() if isinstance(answer, str) else ""

    @classmethod
    def get_agents_info(cls) -> List[Dict[str, Any]]:
        """获取所有智能体信息。"""
        if not cls._initialized:
            cls.initialize()

        return [agent.get_info() for agent in cls._agents.values()]


# 便捷函数
def get_coordinator() -> AgentCoordinator:
    """获取协调器实例。"""
    return AgentCoordinator()
