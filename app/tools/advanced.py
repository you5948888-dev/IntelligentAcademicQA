"""高级工具模块。

提供更多实用工具：
- 天气查询
- 计算器
- 翻译
- 文本摘要
"""

import json
import re
from typing import List, Dict, Any

from .base import BaseTool, ToolParameter, register_tool
from ..core import get_logger

logger = get_logger(__name__)


class CalculatorTool(BaseTool):
    """计算器工具。"""
    
    name = "calculator"
    description = "执行数学计算，支持基本运算和常用数学函数"
    
    def get_parameters(self) -> List[ToolParameter]:
        return [
            ToolParameter(
                name="expression",
                type="string",
                description="数学表达式，如 2+3*4, sqrt(16), sin(3.14)",
                required=True
            ),
        ]
    
    def execute(self, **kwargs) -> str:
        """执行计算。"""
        expression = kwargs.get("expression", "")
        
        try:
            # 安全的数学函数
            safe_dict = {
                "abs": abs,
                "round": round,
                "int": int,
                "float": float,
                "pow": pow,
                "sum": sum,
                "max": max,
                "min": min,
                "sqrt": lambda x: x ** 0.5,
                "sin": lambda x: __import__('math').sin(x),
                "cos": lambda x: __import__('math').cos(x),
                "tan": lambda x: __import__('math').tan(x),
                "log": lambda x: __import__('math').log(x),
                "pi": __import__('math').pi,
                "e": __import__('math').e,
            }
            
            # 替换中文符号
            expression = expression.replace('×', '*').replace('÷', '/').replace('（', '(').replace('）', ')')
            
            result = eval(expression, {"__builtins__": {}}, safe_dict)
            return f"计算结果: {expression} = {result}"
        except Exception as e:
            return f"计算失败: {str(e)}"


class TextSummarizerTool(BaseTool):
    """文本摘要工具。"""
    
    name = "summarize_text"
    description = "对长文本进行摘要，提取关键信息"
    
    def get_parameters(self) -> List[ToolParameter]:
        return [
            ToolParameter(
                name="text",
                type="string",
                description="需要摘要的文本",
                required=True
            ),
            ToolParameter(
                name="max_length",
                type="integer",
                description="摘要最大长度（字符数），默认200",
                required=False
            ),
        ]
    
    def execute(self, **kwargs) -> str:
        """执行摘要。"""
        text = kwargs.get("text", "")
        max_length = kwargs.get("max_length", 200)
        
        if len(text) <= max_length:
            return text
        
        # 简单提取式摘要：取前N个句子
        sentences = re.split(r'[。！？]', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        summary = ""
        for sentence in sentences:
            if len(summary) + len(sentence) <= max_length:
                summary += sentence + "。"
            else:
                break
        
        return summary if summary else text[:max_length] + "..."


class KeywordExtractorTool(BaseTool):
    """关键词提取工具。"""
    
    name = "extract_keywords"
    description = "从文本中提取关键词"
    
    def get_parameters(self) -> List[ToolParameter]:
        return [
            ToolParameter(
                name="text",
                type="string",
                description="需要提取关键词的文本",
                required=True
            ),
            ToolParameter(
                name="num_keywords",
                type="integer",
                description="提取关键词数量，默认5",
                required=False
            ),
        ]
    
    def execute(self, **kwargs) -> str:
        """提取关键词。"""
        text = kwargs.get("text", "")
        num_keywords = kwargs.get("num_keywords", 5)
        
        # 提取中文词汇（2-4字）
        words = re.findall(r'[\u4e00-\u9fff]{2,4}', text)
        
        # 统计词频
        word_freq = {}
        for word in words:
            word_freq[word] = word_freq.get(word, 0) + 1
        
        # 按频率排序
        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        
        # 取前N个
        keywords = [word for word, freq in sorted_words[:num_keywords]]
        
        return f"关键词: {', '.join(keywords)}"


class TextTranslatorTool(BaseTool):
    """翻译工具（占位）。"""
    
    name = "translate_text"
    description = "翻译文本（支持中英互译）"
    
    def get_parameters(self) -> List[ToolParameter]:
        return [
            ToolParameter(
                name="text",
                type="string",
                description="需要翻译的文本",
                required=True
            ),
            ToolParameter(
                name="target_lang",
                type="string",
                description="目标语言（en/zh）",
                required=True,
                enum=["en", "zh"]
            ),
        ]
    
    def execute(self, **kwargs) -> str:
        """翻译文本。"""
        text = kwargs.get("text", "")
        target_lang = kwargs.get("target_lang", "en")
        
        # 占位实现，实际应调用翻译API
        return f"[翻译功能待实现] 目标语言: {target_lang}, 原文: {text[:100]}..."


class QuestionGeneratorTool(BaseTool):
    """问题生成工具。"""
    
    name = "generate_questions"
    description = "根据文本生成相关问题"
    
    def get_parameters(self) -> List[ToolParameter]:
        return [
            ToolParameter(
                name="text",
                type="string",
                description="用于生成问题的文本",
                required=True
            ),
            ToolParameter(
                name="num_questions",
                type="integer",
                description="生成问题数量，默认3",
                required=False
            ),
        ]
    
    def execute(self, **kwargs) -> str:
        """生成问题。"""
        text = kwargs.get("text", "")
        num_questions = kwargs.get("num_questions", 3)
        
        # 提取关键信息
        keywords = re.findall(r'[\u4e00-\u9fff]{2,4}', text)
        
        # 基于关键词生成问题模板
        templates = [
            "什么是{keyword}？",
            "{keyword}的定义是什么？",
            "如何理解{keyword}？",
            "{keyword}有哪些特点？",
            "{keyword}的应用场景是什么？",
        ]
        
        questions = []
        seen = set()
        
        for keyword in keywords[:5]:
            for template in templates[:2]:
                question = template.format(keyword=keyword)
                if question not in seen:
                    questions.append(question)
                    seen.add(question)
                    
                if len(questions) >= num_questions:
                    break
            
            if len(questions) >= num_questions:
                break
        
        return "生成的问题:\n" + "\n".join([f"{i+1}. {q}" for i, q in enumerate(questions)])


# 注册高级工具
def register_advanced_tools():
    """注册所有高级工具。"""
    register_tool(CalculatorTool())
    register_tool(TextSummarizerTool())
    register_tool(KeywordExtractorTool())
    register_tool(TextTranslatorTool())
    register_tool(QuestionGeneratorTool())
    logger.info("高级工具注册完成")
