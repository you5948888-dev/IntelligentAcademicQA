"""问答服务模块。

整合RAG和多智能体，提供统一的问答接口。
"""

from typing import Optional, Dict, Any, AsyncIterator

from ..core import get_logger, ExceptionFactory, ErrorCode
from ..agents.coordinator import AgentCoordinator
from ..agents.router import AgentRouter

logger = get_logger(__name__)


class QAService:
    """问答服务。
    
    使用示例：
        # 同步问答
        result = QAService.answer_question("毕业学分要求是什么？")
        
        # 流式问答
        async for chunk in QAService.stream_answer("毕业学分要求是什么？"):
            print(chunk)
        
        # 获取路由信息
        info = QAService.get_routing_info("对比人工智能和计算机专业")
    """
    
    @staticmethod
    def answer_question(
        query: str,
        conversation_id: Optional[int] = None,
        retrieval_context: str = "",
        sources: list = None,
        options: dict = None,
    ) -> Dict[str, Any]:
        """回答问题。
        
        Args:
            query: 用户问题
            conversation_id: 对话ID
            retrieval_context: 检索到的上下文
            sources: 来源列表
            options: 检索选项
            
        Returns:
            回答结果
        """
        try:
            # 构建上下文
            context = {
                "conversation_id": conversation_id,
                "retrieval_context": retrieval_context,
                "sources": sources or [],
                "options": options or {},
            }
            
            # 使用协调器处理（自动路由）
            result = AgentCoordinator.process_with_routing(query, context)
            
            logger.info(
                f"问答完成: mode={result.get('mode')}, "
                f"query={query[:50]}..."
            )
            
            return result
            
        except Exception as e:
            logger.error(f"问答失败: {e}")
            raise ExceptionFactory.wrap_exception(e)
    
    @staticmethod
    def get_routing_info(query: str) -> Dict[str, Any]:
        """获取路由信息（用于调试）。
        
        Args:
            query: 用户问题
            
        Returns:
            路由信息
        """
        return AgentRouter.get_routing_info(query)
    
    @staticmethod
    def get_agents_info() -> list:
        """获取所有智能体信息。"""
        return AgentCoordinator.get_agents_info()
    
    @staticmethod
    def update_routing_config(
        enabled: Optional[bool] = None,
        mode: Optional[str] = None,
        threshold: Optional[float] = None,
        agents: Optional[list] = None,
    ) -> Dict[str, Any]:
        """更新路由配置（运行时）。
        
        Args:
            enabled: 是否启用多智能体
            mode: 模式（auto/always/never）
            threshold: 复杂度阈值
            agents: 启用的智能体列表
            
        Returns:
            更新后的配置
        """
        from ..core import ConfigFactory
        
        config = ConfigFactory()
        
        if enabled is not None:
            config.set("multi_agent.enabled", enabled)
        if mode is not None:
            config.set("multi_agent.mode", mode)
        if threshold is not None:
            config.set("multi_agent.complexity_threshold", threshold)
        if agents is not None:
            config.set("multi_agent.enabled_agents", agents)
        
        return config.get_section("multi_agent")
