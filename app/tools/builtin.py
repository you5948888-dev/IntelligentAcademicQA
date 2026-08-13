"""内置工具模块。

提供常用的内置工具：
- 检索工具
- 知识库查询工具
- 学分计算工具
"""

from typing import List, Dict, Any

from .base import BaseTool, ToolParameter, register_tool
from ..core import get_logger, get_config
from ..core.database import DatabaseFactory

logger = get_logger(__name__)


class KnowledgeSearchTool(BaseTool):
    """知识库检索工具。"""
    
    name = "search_knowledge_base"
    description = "从知识库中检索相关信息，用于回答用户问题"
    
    def get_parameters(self) -> List[ToolParameter]:
        return [
            ToolParameter(
                name="query",
                type="string",
                description="检索关键词或问题",
                required=True
            ),
            ToolParameter(
                name="top_k",
                type="integer",
                description="返回结果数量，默认6",
                required=False
            ),
        ]
    
    def execute(self, **kwargs) -> str:
        """执行检索。"""
        query = kwargs.get("query", "")
        top_k = kwargs.get("top_k", 6)
        
        try:
            # 这里简化实现，实际应该调用RAG管道
            from ..services.qa_service import QAService
            result = QAService.answer_question(
                query=query,
                options={"top_k": top_k}
            )
            return result.get("answer", "未找到相关信息")
        except Exception as e:
            logger.error(f"知识库检索失败: {e}")
            return f"检索失败: {str(e)}"


class MajorInfoTool(BaseTool):
    """专业信息查询工具。"""
    
    name = "get_major_info"
    description = "获取专业详细信息，包括培养方案、学分要求等"
    
    # 专业信息缓存
    MAJOR_INFO = {
        "人工智能": {
            "学院": "计算机学院",
            "学制": "4年",
            "最低学分": 160,
            "主要课程": ["机器学习", "深度学习", "计算机视觉", "自然语言处理"],
            "就业方向": ["AI工程师", "算法工程师", "数据科学家"],
        },
        "计算机科学与技术": {
            "学院": "计算机学院",
            "学制": "4年",
            "最低学分": 160,
            "主要课程": ["数据结构", "操作系统", "计算机网络", "数据库"],
            "就业方向": ["软件工程师", "系统架构师", "技术经理"],
        },
        "软件工程": {
            "学院": "计算机学院",
            "学制": "4年",
            "最低学分": 160,
            "主要课程": ["软件工程", "项目管理", "软件测试", "Web开发"],
            "就业方向": ["软件工程师", "项目经理", "测试工程师"],
        },
    }
    
    def get_parameters(self) -> List[ToolParameter]:
        return [
            ToolParameter(
                name="major_name",
                type="string",
                description="专业名称",
                required=True,
                enum=list(self.MAJOR_INFO.keys())
            ),
        ]
    
    def execute(self, **kwargs) -> str:
        """查询专业信息。"""
        major_name = kwargs.get("major_name", "")
        
        # 模糊匹配
        for key in self.MAJOR_INFO:
            if key in major_name or major_name in key:
                info = self.MAJOR_INFO[key]
                return self._format_info(key, info)
        
        return f"未找到专业: {major_name}"
    
    def _format_info(self, name: str, info: dict) -> str:
        """格式化专业信息。"""
        lines = [f"【{name}专业】"]
        for key, value in info.items():
            if isinstance(value, list):
                lines.append(f"- {key}: {', '.join(value)}")
            else:
                lines.append(f"- {key}: {value}")
        return "\n".join(lines)


class CreditCalculatorTool(BaseTool):
    """学分计算工具。"""
    
    name = "calculate_credits"
    description = "计算毕业学分要求和已修学分"
    
    def get_parameters(self) -> List[ToolParameter]:
        return [
            ToolParameter(
                name="major",
                type="string",
                description="专业名称",
                required=True
            ),
            ToolParameter(
                name="completed_credits",
                type="number",
                description="已修学分（可选）",
                required=False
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


# 注册内置工具
def register_builtin_tools():
    """注册所有内置工具。"""
    register_tool(KnowledgeSearchTool())
    register_tool(MajorInfoTool())
    register_tool(CreditCalculatorTool())
    register_tool(DateTimeTool())
    logger.info("内置工具注册完成")
