"""工具注册表与工具基类的纯逻辑单测（本地桩工具，不触碰真实工具链）。"""

import pytest

from app.core.exceptions import NotFoundException, ValidationException
from app.tools.base import BaseTool, ToolParameter, ToolRegistry
from app.tools.registry import ToolManager


class _StubTool(BaseTool):
    """最小桩工具，仅用于测基类逻辑，不依赖网络/检索。"""

    name = "stub"
    description = "测试桩工具"

    def get_parameters(self):
        return [
            ToolParameter(name="query", description="查询词"),
            ToolParameter(name="limit", description="条数", required=False, enum=["1", "5", "10"]),
        ]

    def execute(self, **kwargs):
        return f"stub:{kwargs.get('query')}:{kwargs.get('limit', 'default')}"


def test_to_schema_openai_format():
    tool = _StubTool()
    schema = tool.to_schema()
    assert schema == {
        "type": "function",
        "function": {
            "name": "stub",
            "description": "测试桩工具",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "查询词"},
                    "limit": {
                        "type": "string",
                        "description": "条数",
                        "enum": ["1", "5", "10"],
                    },
                },
                "required": ["query"],
            },
        },
    }


def test_validate_parameters_required_and_optional():
    tool = _StubTool()
    # 提供全部参数时原样返回。
    assert tool.validate_parameters(query="k", limit="1") == {"query": "k", "limit": "1"}
    # 只提供必需参数（可选缺失）也允许。
    assert tool.validate_parameters(query="k") == {"query": "k"}


def test_validate_parameters_missing_required_raises():
    tool = _StubTool()
    with pytest.raises(ValidationException):
        tool.validate_parameters(limit="1")  # 缺少必需的 query。


def test_registry_register_get_and_execute():
    ToolRegistry.clear()
    tool = _StubTool()
    ToolRegistry.register(tool)
    try:
        assert ToolRegistry.get_tool("stub") is tool
        assert ToolRegistry.execute_tool("stub", query="x") == "stub:x:default"
        schemas = ToolRegistry.get_schemas()
        assert any(s["function"]["name"] == "stub" for s in schemas)
    finally:
        ToolRegistry.clear()


def test_registry_execute_unknown_raises():
    ToolRegistry.clear()
    with pytest.raises(NotFoundException) as ei:
        ToolRegistry.execute_tool("does_not_exist")
    assert "工具不存在" in str(ei.value)


def test_tool_manager_get_all_tools_shape():
    manager = ToolManager()
    manager.initialize()
    tools = manager.get_all_tools()
    # 内置 + 高级工具注册后应至少包含一个工具，且字段齐全。
    assert len(tools) >= 1
    sample = tools[0]
    assert {"name", "description", "parameters"} <= set(sample)
    manager.initialize()  # 重复初始化应幂等。
