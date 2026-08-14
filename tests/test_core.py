"""核心功能测试。"""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestCoreModules:
    """核心模块测试"""
    
    def test_logger_factory(self):
        """测试日志工厂"""
        from app.core import LoggerFactory, get_logger
        
        logger = get_logger("test")
        assert logger is not None
        assert logger.name == "test"
    
    def test_config_factory(self):
        """测试配置工厂"""
        from app.core import ConfigFactory
        
        config = ConfigFactory()
        assert config is not None
    
    def test_exception_factory(self):
        """测试异常工厂"""
        from app.core import ExceptionFactory, ErrorCode
        
        exc = ExceptionFactory.validation("测试错误")
        assert exc.code == ErrorCode.INVALID_PARAMS
        assert "测试错误" in exc.message
    
    def test_response_format(self):
        """测试响应格式"""
        from app.core.response import ApiResponse
        
        resp = ApiResponse.success({"key": "value"})
        assert resp.status_code == 200
        
        resp = ApiResponse.error("错误", 400)
        assert resp.status_code == 400


class TestToolSystem:
    """工具系统测试"""
    
    def test_tool_registry(self):
        """测试工具注册表"""
        from app.tools import ToolRegistry, DateTimeTool
        
        ToolRegistry.register(DateTimeTool())
        tools = ToolRegistry.get_all_tools()
        assert "get_current_datetime" in tools
    
    def test_datetime_tool(self):
        """测试时间工具"""
        from app.tools import ToolRegistry, DateTimeTool
        
        ToolRegistry.register(DateTimeTool())
        result = ToolRegistry.execute_tool("get_current_datetime")
        assert "年" in result
        assert "月" in result
    
    def test_calculator_tool(self):
        """测试计算器工具"""
        from app.tools import ToolRegistry, CalculatorTool
        
        Tool = CalculatorTool()
        result = tool.execute(expression="2+3*4")
        assert "14" in result


class TestAgentSystem:
    """智能体系统测试"""
    
    def test_agent_router(self):
        """测试路由器"""
        from app.agents import AgentRouter
        
        # 简单问题
        c1 = AgentRouter.calculate_complexity("学分要求")
        assert c1 < 0.6
        
        # 复杂问题
        c2 = AgentRouter.calculate_complexity("对比人工智能和计算机专业的区别")
        assert c2 >= 0.6
    
    def test_router_detection(self):
        """测试场景检测"""
        from app.agents import AgentRouter
        
        # 对比类
        c = AgentRouter.calculate_complexity("A和B有什么区别")
        assert c > 0
        
        # 简单查询
        c = AgentRouter.calculate_complexity("学分")
        assert c >= 0


class TestKnowledgeGraph:
    """知识图谱测试"""
    
    def test_get_major_info(self):
        """测试专业查询"""
        from app.knowledge_graph import get_major_info
        
        info = get_major_info("人工智能")
        assert info.get("name") == "人工智能"
        assert info.get("college") == "计算机学院"
    
    def test_compare_majors(self):
        """测试专业对比"""
        from app.knowledge_graph import compare_majors
        
        result = compare_majors("人工智能", "计算机科学与技术")
        assert "major1" in result
        assert "major2" in result


class TestMemory:
    """记忆模块测试"""
    
    def test_conversation_memory(self):
        """测试对话记忆"""
        from app.memory import ConversationMemory
        
        memory = ConversationMemory()
        memory.add_message("test", "user", "你好")
        memory.add_message("test", "assistant", "你好！")
        
        context = memory.get_context_string("test")
        assert "你好" in context
    
    def test_memory_importance(self):
        """测试重要性计算"""
        from app.memory import ConversationMemory
        
        memory = ConversationMemory()
        
        # 普通消息
        i1 = memory._calculate_importance("普通问题", "user")
        
        # 包含关键词
        i2 = memory._calculate_importance("毕业学分要求", "user")
        
        assert i2 > i1


class TestEvaluation:
    """评估模块测试"""
    
    def test_rag_evaluator(self):
        """测试RAG评估器"""
        from app.evaluation import RAGEvaluator
        
        evaluator = RAGEvaluator()
        result = evaluator.evaluate(
            query="学分要求",
            answer="最低160学分",
            contexts=["最低毕业学分要求为160学分"],
        )
        
        assert result.overall_score > 0
        assert result.faithfulness > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
