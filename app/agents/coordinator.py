"""智能体协调器。

协调多个智能体协同工作：
- 智能体注册
- 任务分发
- 结果聚合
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
        
        # 处理请求
        result = coordinator.process("qa", {"query": "什么是RAG？"})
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
    def process_pipeline(cls, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """流水线处理。
        
        按顺序执行多个智能体：
        1. QA智能体生成回答
        2. Reviewer智能体审核回答
        
        Args:
            input_data: 输入数据
            
        Returns:
            处理结果
        """
        if not cls._initialized:
            cls.initialize()
        
        results = {}
        
        # 1. QA智能体
        qa_result = cls.process("qa", input_data)
        results["qa"] = qa_result
        
        # 2. 审核智能体（如果QA成功）
        if qa_result.get("status") == "success":
            review_input = {
                "answer": qa_result.get("answer", ""),
                "context": input_data.get("context", ""),
            }
            review_result = cls.process("reviewer", review_input)
            results["review"] = review_result
            
            # 如果审核不通过，可以重新生成
            if review_result.get("status") == "success":
                review = review_result.get("review", {})
                if not review.get("is_valid", True):
                    logger.warning("回答审核未通过，可能需要重新生成")
        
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
