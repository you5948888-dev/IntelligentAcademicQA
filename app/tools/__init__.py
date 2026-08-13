"""工具模块。

提供Function Calling的工具支持：
- 工具基类（BaseTool）
- 工具注册表（ToolRegistry）
- 内置工具
- 高级工具
"""

from .base import BaseTool, ToolParameter, ToolSchema, ToolRegistry, register_tool, get_tool_registry
from .builtin import (
    KnowledgeSearchTool,
    MajorInfoTool,
    CreditCalculatorTool,
    DateTimeTool,
    register_builtin_tools,
)
from .advanced import (
    CalculatorTool,
    TextSummarizerTool,
    KeywordExtractorTool,
    TextTranslatorTool,
    QuestionGeneratorTool,
    register_advanced_tools,
)

__all__ = [
    # 基础
    "BaseTool",
    "ToolParameter",
    "ToolSchema",
    "ToolRegistry",
    "register_tool",
    "get_tool_registry",
    # 内置工具
    "KnowledgeSearchTool",
    "MajorInfoTool",
    "CreditCalculatorTool",
    "DateTimeTool",
    "register_builtin_tools",
    # 高级工具
    "CalculatorTool",
    "TextSummarizerTool",
    "KeywordExtractorTool",
    "TextTranslatorTool",
    "QuestionGeneratorTool",
    "register_advanced_tools",
]
