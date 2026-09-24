"""内置工具模块。

提供常用的内置工具：
- 检索工具
- 知识库查询工具
- 学分计算工具
"""

from typing import List

from ..core import get_logger
from .base import BaseTool, ToolParameter, register_tool

logger = get_logger(__name__)


class KnowledgeSearchTool(BaseTool):
    """知识库检索工具。"""

    name = "search_knowledge_base"
    description = "从知识库中检索相关信息，用于回答用户问题"

    def get_parameters(self) -> List[ToolParameter]:
        return [
            ToolParameter(
                name="query", type="string", description="检索关键词或问题", required=True
            ),
            ToolParameter(
                name="top_k", type="integer", description="返回结果数量，默认6", required=False
            ),
        ]

    def execute(self, **kwargs) -> str:
        """执行检索。"""
        query = kwargs.get("query", "")
        top_k = kwargs.get("top_k", 6)

        try:
            # 这里简化实现，实际应该调用RAG管道
            from ..services.qa_service import QAService

            result = QAService.answer_question(query=query, options={"top_k": top_k})
            return result.get("answer", "未找到相关信息")
        except Exception as e:
            logger.error(f"知识库检索失败: {e}")
            return f"检索失败: {str(e)}"


class MajorInfoTool(BaseTool):
    """专业信息查询工具。

    数据来自知识图谱（由知识库文档元数据构建），不再内置写死的专业字典。
    """

    name = "get_major_info"
    description = "查询专业信息，返回所属学院以及知识库中该专业的相关文档"

    def get_parameters(self) -> List[ToolParameter]:
        return [
            ToolParameter(
                name="major_name",
                type="string",
                description="专业名称，如：人工智能",
                required=True,
            ),
        ]

    def execute(self, **kwargs) -> str:
        """查询专业信息。"""
        major_name = str(kwargs.get("major_name", "")).strip()
        if not major_name:
            return "请提供专业名称"

        try:
            from ..services.knowledge_graph_service import KnowledgeGraphService

            info = KnowledgeGraphService.major_info(major_name)
        except Exception as e:
            logger.error(f"专业信息查询失败: {e}")
            return "专业信息查询失败，请稍后重试"

        if "error" in info:
            return f"未找到专业: {major_name}"

        return self._format_info(info)

    def _format_info(self, info: dict) -> str:
        """格式化专业信息。"""
        lines = [f"【{info.get('name')}专业】"]
        if info.get("college"):
            lines.append(f"- 所属学院: {info['college']}")
        lines.append(f"- 知识库相关文档: {info.get('document_count', 0)} 份")

        for document in info.get("documents") or []:
            lines.append(f"  · {document.get('name')}（{document.get('chunk_count', 0)} 个片段）")

        courses = [course.get("name", "") for course in info.get("courses") or []]
        if courses:
            lines.append(f"- 相关课程: {'、'.join(courses)}")

        return "\n".join(lines)


class CreditCalculatorTool(BaseTool):
    """学分计算工具。"""

    name = "calculate_credits"
    description = "计算毕业学分要求和已修学分"

    def get_parameters(self) -> List[ToolParameter]:
        return [
            ToolParameter(name="major", type="string", description="专业名称", required=True),
            ToolParameter(
                name="completed_credits",
                type="number",
                description="已修学分（可选）",
                required=False,
            ),
        ]

    def execute(self, **kwargs) -> str:
        """计算学分。"""
        major = kwargs.get("major", "")
        completed = kwargs.get("completed_credits")

        # 默认学分要求
        required = 160

        result = f"【{major}毕业学分要求】\n"
        result += f"- 最低学分要求: {required}\n"

        if completed is not None:
            remaining = required - completed
            progress = (completed / required) * 100
            result += f"- 已修学分: {completed}\n"
            result += f"- 剩余学分: {remaining}\n"
            result += f"- 完成进度: {progress:.1f}%"

        return result


class DateTimeTool(BaseTool):
    """日期时间工具。"""

    name = "get_current_datetime"
    description = "获取当前日期和时间"

    def get_parameters(self) -> List[ToolParameter]:
        return []

    def execute(self, **kwargs) -> str:
        """获取当前时间。"""
        from datetime import datetime

        now = datetime.now()
        return now.strftime("%Y年%m月%d日 %H:%M:%S")


class KnowledgeGraphQueryTool(BaseTool):
    """知识图谱查询工具。

    图谱由知识库文档元数据构建，包含学院、专业、文档类型、文档四类节点，
    适合回答「某学院有哪些专业」「某专业有哪些文档」这类结构化问题。
    """

    name = "query_knowledge_graph"
    description = "查询知识图谱：按关键词检索学院/专业/文档等节点，并返回该节点的关联网络"

    # 节点类型中文名，仅用于输出可读性
    NODE_TYPE_LABELS = {
        "college": "学院",
        "major": "专业",
        "doc_type": "文档类型",
        "document": "文档",
        "course": "课程",
        "degree": "学位",
        "policy": "政策",
    }

    def get_parameters(self) -> List[ToolParameter]:
        return [
            ToolParameter(
                name="keyword",
                type="string",
                description="节点名称关键词，如：计算机学院、人工智能",
                required=True,
            ),
            ToolParameter(
                name="node_type",
                type="string",
                description="节点类型：college/major/doc_type/document，留空表示不限",
                required=False,
            ),
            ToolParameter(
                name="depth",
                type="integer",
                description="关联网络展开层数，默认1，最大3",
                required=False,
            ),
        ]

    def execute(self, **kwargs) -> str:
        """查询知识图谱。"""
        keyword = str(kwargs.get("keyword", "")).strip()
        if not keyword:
            return "请提供要查询的关键词"

        node_type = kwargs.get("node_type") or None
        try:
            depth = max(1, min(int(kwargs.get("depth") or 1), 3))
        except (TypeError, ValueError):
            depth = 1

        try:
            from ..services.knowledge_graph_service import KnowledgeGraphService

            nodes = KnowledgeGraphService.search_nodes(
                keyword=keyword, node_type=node_type, limit=5
            )
            if not nodes:
                return f"知识图谱中未找到与「{keyword}」相关的节点"

            lines = [f"知识图谱匹配到 {len(nodes)} 个节点："]
            lines.extend(f"- {node['name']}（{self._type_label(node['type'])}）" for node in nodes)

            lines.extend(self._format_neighbors(nodes[0], depth))
        except Exception as e:
            logger.error(f"知识图谱查询失败: {e}")
            return "知识图谱查询失败，请稍后重试"

        return "\n".join(lines)

    def _type_label(self, node_type: str) -> str:
        return self.NODE_TYPE_LABELS.get(node_type, node_type)

    def _format_neighbors(self, node: dict, depth: int) -> List[str]:
        """格式化某个节点的关联关系，便于直接拼进提示词。"""
        from ..services.knowledge_graph_service import KnowledgeGraphService

        subgraph = KnowledgeGraphService.get_neighbors(node["id"], depth)
        names = {item["id"]: item["name"] for item in subgraph["nodes"]}

        lines = [f"「{node['name']}」的关联关系："]
        lines.extend(
            f"- {names.get(edge['source'], edge['source'])} "
            f"-[{edge['type']}]-> {names.get(edge['target'], edge['target'])}"
            for edge in subgraph["edges"]
        )
        if len(lines) == 1:
            lines.append("- 暂无关联节点")
        return lines


# 注册内置工具
def register_builtin_tools():
    """注册所有内置工具。"""
    register_tool(KnowledgeSearchTool())
    register_tool(MajorInfoTool())
    register_tool(KnowledgeGraphQueryTool())
    register_tool(CreditCalculatorTool())
    register_tool(DateTimeTool())
    logger.info("内置工具注册完成")
