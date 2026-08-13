"""智能体协调器。

协调多个智能体协同工作：
- 智能体注册
- 任务分发
- 结果聚合
- 路由判断
"""

from typing import Optional, Any, Dict, List

from ..core import get_logger, ExceptionFactory, ErrorCode
from .base_agent import BaseAgent, AgentRole, QAAgent, DocAnalyzerAgent, RecommenderAgent, ReviewerAgent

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
    def get_agent(cls, role: str) -> Optional[BaseAgent]:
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
            raise ExceptionFactory.wrap_exception(e)
    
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
                review_result = cls.process("reviewer", {
                    "answer": qa_result.get("answer", ""),
                    "context": context.get("retrieval_context", ""),
                    "query": query,
                })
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
                recommend_result = cls.process("recommender", {
                    "query": query,
                    "context": context,
                    "history": context.get("history", []),
                })
                results["recommendations"] = recommend_result.get("recommendations", [])
            except Exception as e:
                logger.error(f"推荐智能体失败: {e}")
                results["recommendations"] = []
        
        return results
    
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
