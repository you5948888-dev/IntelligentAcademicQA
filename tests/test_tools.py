"""工具模块测试。"""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.tools import (
    BaseTool,
    ToolParameter,
    ToolRegistry,
    MajorInfoTool,
    CreditCalculatorTool,
    DateTimeTool,
)


class TestToolRegistry:
    """工具注册表测试。"""
    
    def setup_method(self):
        """测试前准备。"""
        ToolRegistry.clear()
    
    def test_register_tool(self):
        """测试注册工具。"""
        tool = DateTimeTool()
        ToolRegistry.register(tool)
        
        assert "get_current_datetime" in ToolRegistry.get_all_tools()
    
    def test_get_schemas(self):
        """测试获取Schema。"""
        tool = MajorInfoTool()
        ToolRegistry.register(tool)
        
        schemas = ToolRegistry.get_schemas()
        assert len(schemas) == 1
        assert schemas[0]["function"]["name"] == "get_major_info"
    
    def test_execute_tool(self):
        """测试执行工具。"""
        tool = DateTimeTool()
        ToolRegistry.register(tool)
        
        result = ToolRegistry.execute_tool("get_current_datetime")
        assert "年" in result and "月" in result
    
    def test_execute_not_found(self):
        """测试工具不存在。"""
        with pytest.raises(Exception):
            ToolRegistry.execute_tool("nonexistent_tool")


class TestMajorInfoTool:
    """专业信息工具测试。"""
    
    def test_get_parameters(self):
        """测试获取参数。"""
        tool = MajorInfoTool()
        params = tool.get_parameters()
        
        assert len(params) == 1
        assert params[0].name == "major_name"
    
    def test_execute(self):
        """测试执行。"""
        tool = MajorInfoTool()
        result = tool.execute(major_name="人工智能")
        
        assert "人工智能" in result
        assert "160" in result
    
    def test_execute_not_found(self):
        """测试专业不存在。"""
        tool = MajorInfoTool()
        result = tool.execute(major_name="不存在的专业")
        
        assert "未找到" in result


class TestCreditCalculatorTool:
    """学分计算工具测试。"""
    
    def test_execute_basic(self):
        """测试基本执行。"""
        tool = CreditCalculatorTool()
        result = tool.execute(major="人工智能")
        
        assert "160" in result
    
    def test_execute_with_completed(self):
        """测试带已修学分。"""
        tool = CreditCalculatorTool()
        result = tool.execute(major="人工智能", completed_credits=100)
        
        assert "100" in result
        assert "60" in result  # 剩余学分


class TestDateTimeTool:
    """日期时间工具测试。"""
    
    def test_execute(self):
        """测试执行。"""
        tool = DateTimeTool()
        result = tool.execute()
        
        assert "年" in result
        assert "月" in result
        assert "日" in result


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
