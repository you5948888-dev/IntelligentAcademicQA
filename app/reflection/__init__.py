"""反思模块。

提供答案反思和改进功能：
- 答案质量评估
- 自我反思
- 答案改进
"""

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Dict, List

from ..core import LLMFactory, get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# 中文关键词抽取（与评估模块保持一致：连续汉字按二元组切分）
# ---------------------------------------------------------------------------
_han_run_re = re.compile(r"[\u4e00-\u9fff]+")


def _extract_keywords(text: str) -> set:
    keywords = set()
    for run in _han_run_re.findall(text):
        if len(run) == 1:
            keywords.add(run)
        else:
            for i in range(len(run) - 1):
                keywords.add(run[i : i + 2])
    return keywords


class QualityLevel(StrEnum):
    """质量等级。"""

    EXCELLENT = "excellent"  # 优秀 90-100
    GOOD = "good"  # 良好 70-89
    FAIR = "fair"  # 一般 50-69
    POOR = "poor"  # 差 0-49


@dataclass
class ReflectionResult:
    """反思结果。"""

    quality_score: float  # 质量分数 0-100
    quality_level: QualityLevel
    issues: List[str]  # 发现的问题
    suggestions: List[str]  # 改进建议
    need_regenerate: bool  # 是否需要重新生成
    improved_answer: str | None = None  # 改进后的答案

    def to_dict(self) -> Dict[str, Any]:
        return {
            "quality_score": self.quality_score,
            "quality_level": self.quality_level.value,
            "issues": self.issues,
            "suggestions": self.suggestions,
            "need_regenerate": self.need_regenerate,
            "has_improved": self.improved_answer is not None,
        }


class AnswerEvaluator:
    """答案评估器。

    评估答案的质量，包括：
    - 相关性：是否回答了问题
    - 完整性：是否完整回答
    - 准确性：信息是否准确
    - 清晰度：表达是否清晰
    """

    def __init__(self):
        """初始化评估器。"""
        self.logger = get_logger("reflection.evaluator")

    def evaluate(
        self,
        query: str,
        answer: str,
        contexts: List[str] | None = None,
    ) -> ReflectionResult:
        """评估答案质量。

        Args:
            query: 用户问题
            answer: 生成的答案
            contexts: 检索到的上下文片段列表

        Returns:
            反思结果
        """
        context = "\n".join(contexts or [])

        self.logger.info(f"评估答案质量: {query[:50]}...")

        # 规则评估
        rule_score, rule_issues = self._rule_based_evaluate(query, answer, context)

        # LLM评估（可选）
        llm_score, llm_issues = 0, []
        try:
            llm_score, llm_issues = self._llm_based_evaluate(query, answer, context)
        except Exception as e:
            self.logger.warning(f"LLM评估失败: {e}")

        # 综合分数
        if llm_score > 0:
            final_score = rule_score * 0.4 + llm_score * 0.6
        else:
            final_score = rule_score

        # 合并问题
        all_issues = rule_issues + llm_issues
        all_issues = list(set(all_issues))  # 去重

        # 生成建议
        suggestions = self._generate_suggestions(all_issues)

        # 确定质量等级
        quality_level = self._get_quality_level(final_score)

        # 是否需要重新生成
        need_regenerate = final_score < 60

        self.logger.info(f"评估完成: 分数={final_score:.1f}, 等级={quality_level.value}")

        return ReflectionResult(
            quality_score=final_score,
            quality_level=quality_level,
            issues=all_issues,
            suggestions=suggestions,
            need_regenerate=need_regenerate,
        )

    def _rule_based_evaluate(
        self,
        query: str,
        answer: str,
        context: str,
    ) -> tuple[float, List[str]]:
        """基于规则的评估。"""
        score = 100.0
        issues = []

        # 1. 检查答案长度
        if len(answer) < 20:
            score -= 30
            issues.append("答案过短")
        elif len(answer) > 2000:
            score -= 10
            issues.append("答案过长")

        # 2. 检查是否包含"抱歉"、"不知道"等
        negative_patterns = ["抱歉", "不知道", "无法回答", "没有相关信息", "不确定"]
        for pattern in negative_patterns:
            if pattern in answer:
                score -= 20
                issues.append(f"答案包含否定词: {pattern}")
                break

        # 3. 检查是否与问题相关
        query_keywords = _extract_keywords(query)
        answer_keywords = _extract_keywords(answer)

        relevant = True
        if query_keywords:
            overlap = len(query_keywords & answer_keywords) / len(query_keywords)
            relevant = overlap >= 0.2

        # 若答案包含上下文中出现的数字，也视作相关（提高数字类答案的评分）
        if not relevant and context:
            answer_numbers = set(re.findall(r"\d+", answer))
            context_numbers = set(re.findall(r"\d+", context))
            if answer_numbers & context_numbers:
                relevant = True

        if not relevant:
            score -= 20
            issues.append("答案与问题相关性低")

        # 4. 检查是否有具体数据
        numbers = re.findall(r"\d+", answer)
        if not numbers and ("学分" in query or "多少" in query):
            score -= 15
            issues.append("缺少具体数据")

        # 5. 检查上下文利用
        if context:
            context_keywords = _extract_keywords(context[:500])
            if context_keywords:
                context_usage = len(answer_keywords & context_keywords) / len(context_keywords)
                if context_usage < 0.1 and not numbers:
                    score -= 10
                    issues.append("未充分利用检索上下文")

        return max(score, 0), issues

    def _llm_based_evaluate(
        self,
        query: str,
        answer: str,
        context: str,
    ) -> tuple[float, List[str]]:
        """基于LLM的评估。"""
        llm = LLMFactory.get_llm()

        prompt = f"""请评估以下问答的质量，给出0-100的分数和问题列表。

用户问题：{query}

生成答案：{answer}

参考上下文：{context[:500] if context else "无"}

请用以下JSON格式回复：
{{"score": 分数, "issues": ["问题1", "问题2"]}}

只回复JSON，不要其他内容。"""

        try:
            response = llm.invoke(prompt)

            # 解析JSON
            import json

            # 提取JSON部分
            json_match = re.search(r"\{.*\}", response, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                return result.get("score", 70), result.get("issues", [])
        except Exception as e:
            self.logger.error(f"LLM评估解析失败: {e}")

        return 0, []

    def _generate_suggestions(self, issues: List[str]) -> List[str]:
        """根据问题生成建议。"""
        suggestions = []

        issue_suggestion_map = {
            "答案过短": "请提供更详细的解释和例子",
            "答案过长": "请精简答案，突出重点",
            "答案与问题相关性低": "请确保答案直接回答用户问题",
            "缺少具体数据": "请提供具体的数字和数据",
            "未充分利用检索上下文": "请参考检索到的信息来回答",
        }

        for issue in issues:
            if issue in issue_suggestion_map:
                suggestions.append(issue_suggestion_map[issue])

        return suggestions

    def _get_quality_level(self, score: float) -> QualityLevel:
        """获取质量等级。"""
        if score >= 90:
            return QualityLevel.EXCELLENT
        elif score >= 70:
            return QualityLevel.GOOD
        elif score >= 50:
            return QualityLevel.FAIR
        else:
            return QualityLevel.POOR


class ReflectionAgent:
    """反思智能体。

    负责评估答案质量，必要时进行改进。

    使用示例：
        agent = ReflectionAgent()
        result = agent.reflect(
            query="人工智能专业学分要求",
            answer="人工智能专业最低160学分",
            context="..."
        )

        if result.need_regenerate:
            improved = result.improved_answer
    """

    def __init__(self, auto_improve: bool = True):
        """初始化反思智能体。

        Args:
            auto_improve: 是否需要改进时自动改进
        """
        self.evaluator = AnswerEvaluator()
        self.auto_improve = auto_improve
        self.logger = get_logger("reflection.agent")

    def reflect(
        self,
        query: str,
        answer: str,
        contexts: List[str] | None = None,
        auto_improve: bool | None = None,
    ) -> ReflectionResult:
        """反思答案。

        Args:
            query: 用户问题
            answer: 生成的答案
            contexts: 检索到的上下文片段列表
            auto_improve: 是否自动改进（None 时使用构造参数）

        Returns:
            反思结果
        """
        context = "\n".join(contexts or [])
        should_improve = self.auto_improve if auto_improve is None else auto_improve

        self.logger.info(f"开始反思: {query[:50]}...")

        # 评估质量
        result = self.evaluator.evaluate(query, answer, contexts)

        # 如果需要改进且开启自动改进
        if result.need_regenerate and should_improve:
            self.logger.info("尝试改进答案...")
            improved = self._improve_answer(query, answer, context, result.issues)
            if improved:
                result.improved_answer = improved
                self.logger.info("答案改进完成")

        return result

    def _improve_answer(
        self,
        query: str,
        original_answer: str,
        context: str,
        issues: List[str],
    ) -> str | None:
        """改进答案。"""
        llm = LLMFactory.get_llm()

        issues_text = "\n".join([f"- {issue}" for issue in issues])

        prompt = f"""请改进以下答案，解决存在的问题。

用户问题：{query}

原始答案：{original_answer}

参考上下文：{context[:500] if context else "无"}

存在的问题：
{issues_text}

请生成一个改进后的答案（直接输出答案，不要解释）："""

        try:
            improved = llm.invoke(prompt)

            # 验证改进后的答案
            if improved and len(improved) > 20 and improved != original_answer:
                return improved
        except Exception as e:
            self.logger.error(f"答案改进失败: {e}")

        return None


# 便捷函数
def reflect_answer(
    query: str,
    answer: str,
    contexts: List[str] | None = None,
) -> ReflectionResult:
    """反思答案。"""
    agent = ReflectionAgent()
    return agent.reflect(query, answer, contexts)
