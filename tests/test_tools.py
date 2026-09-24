"""工具模块测试。"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core.exceptions import NotFoundException, ValidationException
from app.tools import (
    CreditCalculatorTool,
    DateTimeTool,
    KnowledgeGraphQueryTool,
    MajorInfoTool,
    ToolRegistry,
)
from app.tools.base import BaseTool, ToolParameter
from app.tools.registry import ToolManager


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
        with pytest.raises(NotFoundException):
            ToolRegistry.execute_tool("nonexistent_tool")


class TestMajorInfoTool:
    """专业信息工具测试（图谱数据源用桩替换，不触碰真实知识库）。"""

    @pytest.fixture
    def stub_major_info(self, monkeypatch):
        """把 KnowledgeGraphService.major_info 换成确定性桩。"""
        from app.services import knowledge_graph_service

        def fake(cls, major_name):
            if major_name != "人工智能":
                return {"error": f"未找到专业: {major_name}"}
            return {
                "id": "major::人工智能",
                "name": "人工智能",
                "college": "计算机学院",
                "properties": {"required_credits": 160},
                "courses": [{"name": "机器学习", "credits": 3, "type": "required"}],
                "documents": [{"name": "人工智能专业培养方案.pdf", "chunk_count": 12}],
                "document_count": 1,
            }

        monkeypatch.setattr(
            knowledge_graph_service.KnowledgeGraphService, "major_info", classmethod(fake)
        )

    def test_get_parameters(self):
        """测试获取参数。"""
        tool = MajorInfoTool()
        params = tool.get_parameters()

        assert len(params) == 1
        assert params[0].name == "major_name"

    def test_execute(self, stub_major_info):
        """测试执行。"""
        result = MajorInfoTool().execute(major_name="人工智能")

        assert "人工智能" in result
        assert "计算机学院" in result
        assert "人工智能专业培养方案.pdf" in result
        assert "12" in result

    def test_execute_without_documents(self, monkeypatch):
        """无关联文档时如实展示 0 份。"""
        from app.services import knowledge_graph_service

        monkeypatch.setattr(
            knowledge_graph_service.KnowledgeGraphService,
            "major_info",
            classmethod(lambda cls, name: {"name": name, "college": None, "document_count": 0}),
        )

        result = MajorInfoTool().execute(major_name="新专业")

        assert "知识库相关文档: 0 份" in result

    def test_execute_empty_name(self):
        """未提供专业名时提示参数。"""
        assert MajorInfoTool().execute() == "请提供专业名称"

    def test_execute_not_found(self, stub_major_info):
        """测试专业不存在。"""
        result = MajorInfoTool().execute(major_name="不存在的专业")

        assert "未找到" in result


class TestKnowledgeGraphQueryTool:
    """知识图谱查询工具测试（图谱服务用桩替换）。"""

    @pytest.fixture
    def stub_graph_service(self, monkeypatch):
        from app.services import knowledge_graph_service

        nodes = [
            {
                "id": "college::计算机学院",
                "name": "计算机学院",
                "type": "college",
                "properties": {},
            },
        ]
        neighbors = {
            "root": "college::计算机学院",
            "nodes": [
                {
                    "id": "college::计算机学院",
                    "name": "计算机学院",
                    "type": "college",
                    "properties": {},
                },
                {"id": "major::人工智能", "name": "人工智能", "type": "major", "properties": {}},
            ],
            "edges": [
                {
                    "source": "major::人工智能",
                    "target": "college::计算机学院",
                    "type": "belongs_to",
                }
            ],
        }
        monkeypatch.setattr(
            knowledge_graph_service.KnowledgeGraphService,
            "search_nodes",
            classmethod(lambda cls, keyword="", node_type=None, limit=20: nodes),
        )
        monkeypatch.setattr(
            knowledge_graph_service.KnowledgeGraphService,
            "get_neighbors",
            classmethod(lambda cls, node_id, depth=1: neighbors),
        )

    def test_get_parameters(self):
        params = KnowledgeGraphQueryTool().get_parameters()
        assert [p.name for p in params] == ["keyword", "node_type", "depth"]
        assert [p.required for p in params] == [True, False, False]

    def test_execute_empty_keyword(self):
        assert KnowledgeGraphQueryTool().execute(keyword="  ") == "请提供要查询的关键词"

    def test_execute_formats_nodes_and_relations(self, stub_graph_service):
        result = KnowledgeGraphQueryTool().execute(keyword="计算机学院", depth=1)

        assert "匹配到 1 个节点" in result
        assert "- 计算机学院（学院）" in result
        assert "人工智能 -[belongs_to]-> 计算机学院" in result

    def test_execute_depth_is_clamped(self, stub_graph_service, monkeypatch):
        from app.services import knowledge_graph_service

        captured = []

        def fake_neighbors(cls, node_id, depth=1):
            captured.append(depth)
            return {"root": node_id, "nodes": [], "edges": []}

        monkeypatch.setattr(
            knowledge_graph_service.KnowledgeGraphService,
            "get_neighbors",
            classmethod(fake_neighbors),
        )

        KnowledgeGraphQueryTool().execute(keyword="计算机学院", depth="99")
        KnowledgeGraphQueryTool().execute(keyword="计算机学院", depth="not-a-number")

        assert captured == [3, 1]

    def test_execute_no_match(self, monkeypatch):
        from app.services import knowledge_graph_service

        monkeypatch.setattr(
            knowledge_graph_service.KnowledgeGraphService,
            "search_nodes",
            classmethod(lambda cls, keyword="", node_type=None, limit=20: []),
        )

        assert "未找到" in KnowledgeGraphQueryTool().execute(keyword="量子计算")

    def test_execute_service_failure(self, monkeypatch):
        from app.services import knowledge_graph_service

        def boom(cls, keyword="", node_type=None, limit=20):
            raise RuntimeError("图谱不可用")

        monkeypatch.setattr(
            knowledge_graph_service.KnowledgeGraphService, "search_nodes", classmethod(boom)
        )

        result = KnowledgeGraphQueryTool().execute(keyword="计算机学院")
        assert "查询失败" in result

    def test_type_label_fallback(self):
        tool = KnowledgeGraphQueryTool()
        assert tool._type_label("college") == "学院"
        assert tool._type_label("unknown") == "unknown"

    def test_format_neighbors_without_edges(self, monkeypatch):
        from app.services import knowledge_graph_service

        monkeypatch.setattr(
            knowledge_graph_service.KnowledgeGraphService,
            "get_neighbors",
            classmethod(lambda cls, node_id, depth=1: {"root": node_id, "nodes": [], "edges": []}),
        )

        lines = KnowledgeGraphQueryTool()._format_neighbors(
            {"id": "major::人工智能", "name": "人工智能"}, 1
        )
        assert lines == ["「人工智能」的关联关系：", "- 暂无关联节点"]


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


# ---------------------------------------------------------------------------
# 以下为补充的工具基类/注册表纯逻辑单测（本地桩工具，不触碰真实工具链）。
# ---------------------------------------------------------------------------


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


def test_stub_to_schema_openai_format():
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


def test_stub_validate_parameters_required_and_optional():
    tool = _StubTool()
    # 提供全部参数时原样返回。
    assert tool.validate_parameters(query="k", limit="1") == {"query": "k", "limit": "1"}
    # 只提供必需参数（可选缺失）也允许。
    assert tool.validate_parameters(query="k") == {"query": "k"}


def test_stub_missing_required_raises():
    tool = _StubTool()
    with pytest.raises(ValidationException):
        tool.validate_parameters(limit="1")  # 缺少必需的 query。


def test_stub_registry_register_get_and_execute():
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


def test_tool_manager_get_all_tools_shape():
    manager = ToolManager()
    manager.initialize()
    tools = manager.get_all_tools()
    # 内置 + 高级工具注册后应至少包含一个工具，且字段齐全。
    assert len(tools) >= 1
    sample = tools[0]
    assert {"name", "description", "parameters"} <= set(sample)
    manager.initialize()  # 重复初始化应幂等。


def test_tool_manager_get_tool_and_execute():
    ToolRegistry.clear()
    tool = _StubTool()
    ToolRegistry.register(tool)
    manager = ToolManager()
    try:
        assert manager.get_tool("stub") is tool
        assert manager.execute_tool("stub", query="k") == "stub:k:default"
        schemas = manager.get_schemas()
        assert any(s["function"]["name"] == "stub" for s in schemas)
    finally:
        ToolRegistry.clear()


def test_tool_manager_get_missing_tool_returns_none():
    ToolRegistry.clear()
    manager = ToolManager()
    assert manager.get_tool("missing") is None


def test_get_tool_manager_creates_singleton(monkeypatch):
    import app.tools.registry as registry_module

    # 重置全局单例，验证懒创建路径（含 initialize 幂等）。
    monkeypatch.setattr(registry_module, "_tool_manager", None)
    try:
        manager1 = registry_module.get_tool_manager()
        manager2 = registry_module.get_tool_manager()
        assert manager1 is manager2
        assert manager1._initialized
    finally:
        monkeypatch.setattr(registry_module, "_tool_manager", None)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
