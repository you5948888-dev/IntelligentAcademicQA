"""RAG评估模块。

提供RAG系统评估功能：
- RAGAS风格评估
- 检索质量评估
- 生成质量评估
- 端到端评估
"""

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Set

from ..core import LLMFactory, get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# 中文关键词抽取
#
# 简单实现：对汉字连续片段取"字符二元组"(bigram) 作为关键词，同时保留 ASCII 词/数字。
# 二值化表达能较好捕捉中文词语边界（如 "人工智能" -> 人工/工智/智能），
# 从而避免把整段连续中文当作单个"关键词"导致无法匹配的问题。
# ---------------------------------------------------------------------------
_han_run_re = re.compile(r"[\u4e00-\u9fff]+")
_word_re = re.compile(r"[a-zA-Z][a-zA-Z0-9_]*")
_digit_re = re.compile(r"\d+")


def _extract_keywords(text: str) -> Set[str]:
    """从文本中抽取用于匹配的关键词集合。

    规则：
    - 连续汉字片段按字符二元组切分，单字片段原样保留；
    - ASCII 单词（含下划线，忽略大小写，长度 >= 2）保留；
    - 数字使用独立抽取函数，不混入关键词集合。
    """
    keywords: Set[str] = set()
    for run in _han_run_re.findall(text):
        if len(run) == 1:
            keywords.add(run)
        else:
            for i in range(len(run) - 1):
                keywords.add(run[i : i + 2])
    for w in _word_re.findall(text):
        if len(w) >= 2:
            keywords.add(w.lower())
    return keywords


def _extract_numbers(text: str) -> Set[str]:
    """抽取文本中的所有数字。"""
    return set(_digit_re.findall(text))


@dataclass
class EvalSample:
    """评估样本。"""

    query: str
    answer: str
    contexts: List[str]
    ground_truth: str | None = None  # 标准答案（如果有）


@dataclass
class EvalResult:
    """评估结果。"""

    # 检索指标
    context_relevancy: float = 0.0  # 上下文相关性
    context_precision: float = 0.0  # 上下文精确度
    context_recall: float = 0.0  # 上下文召回率

    # 生成指标
    faithfulness: float = 0.0  # 忠实度（是否基于上下文）
    answer_relevancy: float = 0.0  # 答案相关性
    correctness: float = 0.0  # 正确性（如果有标准答案）

    # 综合分数
    overall_score: float = 0.0

    # 详细信息
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "retrieval": {
                "context_relevancy": round(self.context_relevancy, 4),
                "context_precision": round(self.context_precision, 4),
                "context_recall": round(self.context_recall, 4),
            },
            "generation": {
                "faithfulness": round(self.faithfulness, 4),
                "answer_relevancy": round(self.answer_relevancy, 4),
                "correctness": round(self.correctness, 4),
            },
            "overall_score": round(self.overall_score, 4),
            "details": self.details,
        }


class RAGEvaluator:
    """RAG评估器。

    实现RAGAS风格的评估指标。

    使用示例：
        evaluator = RAGEvaluator()
        result = evaluator.evaluate(
            query="人工智能专业学分要求",
            answer="最低160学分",
            contexts=["培养方案显示..."],
            ground_truth="160学分"
        )
    """

    def __init__(self):
        """初始化评估器。"""
        self.logger = get_logger("evaluation.rag")
        self._llm = None

    def _get_llm(self):
        """获取LLM。"""
        if self._llm is None:
            try:
                self._llm = LLMFactory.get_llm()
            except Exception:
                self._llm = None
        return self._llm

    def evaluate(
        self,
        query: str,
        answer: str,
        contexts: List[str],
        ground_truth: str | None = None,
    ) -> EvalResult:
        """评估单个样本。

        Args:
            query: 用户问题
            answer: 生成的答案
            contexts: 检索到的上下文列表
            ground_truth: 标准答案（可选）

        Returns:
            评估结果
        """
        self.logger.info(f"评估样本: {query[:50]}...")

        result = EvalResult()

        # 1. 评估检索质量
        result.context_relevancy = self._eval_context_relevancy(query, contexts)
        result.context_precision = self._eval_context_precision(query, contexts)
        result.context_recall = self._eval_context_recall(query, answer, contexts)

        # 2. 评估生成质量
        result.faithfulness = self._eval_faithfulness(answer, contexts)
        result.answer_relevancy = self._eval_answer_relevancy(query, answer)

        # 3. 如果有标准答案，评估正确性
        if ground_truth:
            result.correctness = self._eval_correctness(answer, ground_truth)

        # 4. 计算综合分数
        result.overall_score = self._calculate_overall_score(result)

        return result

    def evaluate_batch(
        self,
        samples: List[EvalSample],
    ) -> Dict[str, Any]:
        """批量评估。

        Args:
            samples: 评估样本列表

        Returns:
            汇总结果
        """
        self.logger.info(f"批量评估: {len(samples)} 个样本")

        results = []
        for sample in samples:
            result = self.evaluate(
                query=sample.query,
                answer=sample.answer,
                contexts=sample.contexts,
                ground_truth=sample.ground_truth,
            )
            results.append(result)

        # 汇总
        return self._aggregate_results(results)

    def _eval_context_relevancy(self, query: str, contexts: List[str]) -> float:
        """评估上下文相关性。

        计算上下文中有多少与问题相关。
        """
        if not contexts:
            return 0.0

        # 提取查询关键词
        query_keywords = _extract_keywords(query)

        if not query_keywords:
            return 0.5

        # 计算每个上下文的相关性
        relevancy_scores = []
        for ctx in contexts:
            ctx_keywords = _extract_keywords(ctx)
            if ctx_keywords:
                overlap = len(query_keywords & ctx_keywords) / len(query_keywords)
                relevancy_scores.append(min(overlap * 2, 1.0))  # 放大系数
            else:
                relevancy_scores.append(0.0)

        return sum(relevancy_scores) / len(relevancy_scores)

    def _eval_context_precision(self, query: str, contexts: List[str]) -> float:
        """评估上下文精确度。

        检索到的上下文中有多少是真正有用的。
        """
        if not contexts:
            return 0.0

        # 使用LLM评估（如果可用）
        llm = self._get_llm()
        if llm:
            try:
                return self._llm_eval_precision(query, contexts, llm)
            except Exception as e:
                self.logger.warning(f"LLM评估失败，使用规则: {e}")

        # 规则评估：基于长度和关键词
        query_keywords = _extract_keywords(query)

        precision_scores = []
        for ctx in contexts:
            # 过短的上下文可能没用
            if len(ctx) < 20:
                precision_scores.append(0.2)
                continue

            # 检查是否包含查询关键词
            ctx_keywords = _extract_keywords(ctx)
            if query_keywords:
                overlap = len(query_keywords & ctx_keywords) / len(query_keywords)
                precision_scores.append(min(overlap * 1.5, 1.0))
            else:
                precision_scores.append(0.5)

        return sum(precision_scores) / len(precision_scores) if precision_scores else 0.0

    def _eval_context_recall(self, query: str, answer: str, contexts: List[str]) -> float:
        """评估上下文召回率。

        生成答案所需的信息是否都在上下文中。
        """
        if not contexts:
            return 0.0

        # 提取答案中的关键信息
        answer_keywords = _extract_keywords(answer)

        if not answer_keywords:
            return 0.5

        # 检查上下文是否包含答案关键词
        all_ctx = " ".join(contexts)
        ctx_keywords = _extract_keywords(all_ctx)

        if answer_keywords:
            recall = len(answer_keywords & ctx_keywords) / len(answer_keywords)
            return min(recall * 1.2, 1.0)  # 放大系数

        return 0.5

    def _eval_faithfulness(self, answer: str, contexts: List[str]) -> float:
        """评估忠实度。

        答案是否基于上下文，没有幻觉。
        """
        if not contexts:
            return 0.5

        # 检查数字是否在上下文中出现
        answer_numbers = _extract_numbers(answer)
        all_ctx = " ".join(contexts)
        ctx_numbers = _extract_numbers(all_ctx)

        if answer_numbers:
            # 答案中的数字应该来自上下文
            number_match = len(answer_numbers & ctx_numbers) / len(answer_numbers)
            return min(number_match * 1.2, 1.0)

        # 没有数字时，检查关键词
        answer_keywords = _extract_keywords(answer)
        ctx_keywords = _extract_keywords(all_ctx)

        if answer_keywords:
            keyword_match = len(answer_keywords & ctx_keywords) / len(answer_keywords)
            return min(keyword_match * 1.1, 1.0)

        return 0.5

    def _eval_answer_relevancy(self, query: str, answer: str) -> float:
        """评估答案相关性。

        答案是否与问题相关。
        """
        query_keywords = _extract_keywords(query)
        answer_keywords = _extract_keywords(answer)

        if query_keywords:
            overlap = len(query_keywords & answer_keywords) / len(query_keywords)
            return min(overlap * 2, 1.0)

        return 0.5

    def _eval_correctness(self, answer: str, ground_truth: str) -> float:
        """评估正确性。

        与标准答案对比。
        """
        # 提取数字
        answer_numbers = _extract_numbers(answer)
        truth_numbers = _extract_numbers(ground_truth)

        if truth_numbers:
            if answer_numbers:
                number_match = len(answer_numbers & truth_numbers) / len(truth_numbers)
                return number_match
            return 0.0

        # 关键词匹配
        answer_keywords = _extract_keywords(answer)
        truth_keywords = _extract_keywords(ground_truth)

        if truth_keywords:
            overlap = len(answer_keywords & truth_keywords) / len(truth_keywords)
            return min(overlap * 1.5, 1.0)

        return 0.5

    def _llm_eval_precision(self, query: str, contexts: List[str], llm) -> float:
        """使用LLM评估精确度。"""
        contexts_text = "\n".join([f"[{i + 1}] {ctx[:200]}" for i, ctx in enumerate(contexts)])

        prompt = f"""评估以下检索结果对回答问题的帮助程度（0-10分）。

问题：{query}

检索结果：
{contexts_text}

请只回复一个数字（0-10），不要其他内容。"""

        response = llm.invoke(prompt)

        # 提取数字
        import re

        numbers = re.findall(r"\d+", response)
        if numbers:
            score = min(int(numbers[0]), 10) / 10
            return score

        return 0.5

    def _calculate_overall_score(self, result: EvalResult) -> float:
        """计算综合分数。"""
        # 加权平均
        weights = {
            "context_relevancy": 0.15,
            "context_precision": 0.15,
            "context_recall": 0.15,
            "faithfulness": 0.25,
            "answer_relevancy": 0.20,
            "correctness": 0.10,
        }

        score = 0.0
        total_weight = 0.0

        for metric, weight in weights.items():
            value = getattr(result, metric, 0)
            if value > 0:
                score += value * weight
                total_weight += weight

        return score / total_weight if total_weight > 0 else 0.0

    def _aggregate_results(self, results: List[EvalResult]) -> Dict[str, Any]:
        """汇总评估结果。"""
        if not results:
            return {}

        # 计算平均值
        metrics = [
            "context_relevancy",
            "context_precision",
            "context_recall",
            "faithfulness",
            "answer_relevancy",
            "correctness",
            "overall_score",
        ]

        avg_scores = {}
        for metric in metrics:
            values = [getattr(r, metric) for r in results if getattr(r, metric) > 0]
            avg_scores[metric] = sum(values) / len(values) if values else 0

        return {
            "sample_count": len(results),
            "average_scores": {k: round(v, 4) for k, v in avg_scores.items()},
            "timestamp": datetime.now().isoformat(),
        }


# 便捷函数
def evaluate_rag(
    query: str,
    answer: str,
    contexts: List[str],
    ground_truth: str | None = None,
) -> Dict[str, Any]:
    """评估RAG结果。"""
    evaluator = RAGEvaluator()
    result = evaluator.evaluate(query, answer, contexts, ground_truth)
    return result.to_dict()
