"""
RAG评估框架。

参考RAGAS：
- Faithfulness（忠实度）
- Answer Relevancy（答案相关性）
- Context Precision（上下文精确度）
- Context Recall（上下文召回率）
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import re

from ..core import get_logger

logger = get_logger(__name__)


@dataclass
class EvalSample:
    """评估样本"""
    question: str
    answer: str
    contexts: List[str]
    ground_truth: Optional[str] = None


@dataclass
class EvalResult:
    """评估结果"""
    faithfulness: float = 0.0
    answer_relevancy: float = 0.0
    context_precision: float = 0.0
    context_recall: float = 0.0
    overall_score: float = 0.0
    
    def to_dict(self) -> Dict[str, float]:
        return {
            "faithfulness": round(self.faithfulness, 4),
            "answer_relevancy": round(self.answer_relevancy, 4),
            "context_precision": round(self.context_precision, 4),
            "context_recall": round(self.context_recall, 4),
            "overall_score": round(self.overall_score, 4),
        }


class RAGASEvaluator:
    """RAGAS风格评估器"""
    
    def evaluate(self, sample: EvalSample) -> EvalResult:
        """评估单个样本"""
        result = EvalResult()
        
        # 1. 忠实度：答案是否基于上下文
        result.faithfulness = self._eval_faithfulness(
            sample.answer, sample.contexts
        )
        
        # 2. 答案相关性：答案是否回答了问题
        result.answer_relevancy = self._eval_answer_relevancy(
            sample.question, sample.answer
        )
        
        # 3. 上下文精确度：上下文是否相关
        result.context_precision = self._eval_context_precision(
            sample.question, sample.contexts
        )
        
        # 4. 上下文召回率：是否检索到所有相关信息
        result.context_recall = self._eval_context_recall(
            sample.question, sample.answer, sample.contexts
        )
        
        # 5. 综合分数
        result.overall_score = (
            result.faithfulness * 0.3 +
            result.answer_relevancy * 0.3 +
            result.context_precision * 0.2 +
            result.context_recall * 0.2
        )
        
        return result
    
    def evaluate_batch(self, samples: List[EvalSample]) -> Dict[str, Any]:
        """批量评估"""
        results = [self.evaluate(s) for s in samples]
        
        # 计算平均值
        avg = EvalResult()
        for r in results:
            avg.faithfulness += r.faithfulness
            avg.answer_relevancy += r.answer_relevancy
            avg.context_precision += r.context_precision
            avg.context_recall += r.context_recall
            avg.overall_score += r.overall_score
        
        n = len(results)
        avg.faithfulness /= n
        avg.answer_relevancy /= n
        avg.context_precision /= n
        avg.context_recall /= n
        avg.overall_score /= n
        
        return {
            "sample_count": n,
            "average": avg.to_dict(),
            "samples": [r.to_dict() for r in results],
        }
    
    def _eval_faithfulness(self, answer: str, contexts: List[str]) -> float:
        """评估忠实度：答案是否基于上下文"""
        if not contexts:
            return 0.0
        
        # 提取答案中的关键信息
        answer_numbers = set(re.findall(r'\d+', answer))
        answer_keywords = set(re.findall(r'[\u4e00-\u9fff]{2,}', answer))
        
        # 检查是否在上下文中
        all_context = " ".join(contexts)
        context_numbers = set(re.findall(r'\d+', all_context))
        context_keywords = set(re.findall(r'[\u4e00-\u9fff]{2,}', all_context))
        
        # 计算匹配度
        if answer_numbers:
            number_match = len(answer_numbers & context_numbers) / len(answer_numbers)
        else:
            number_match = 1.0
        
        if answer_keywords:
            keyword_match = len(answer_keywords & context_keywords) / len(answer_keywords)
        else:
            keyword_match = 1.0
        
        return (number_match + keyword_match) / 2
    
    def _eval_answer_relevancy(self, question: str, answer: str) -> float:
        """评估答案相关性"""
        question_keywords = set(re.findall(r'[\u4e00-\u9fff]{2,}', question))
        answer_keywords = set(re.findall(r'[\u4e00-\u9fff]{2,}', answer))
        
        if not question_keywords:
            return 0.5
        
        overlap = len(question_keywords & answer_keywords)
        return min(overlap / len(question_keywords) * 2, 1.0)
    
    def _eval_context_precision(self, question: str, contexts: List[str]) -> float:
        """评估上下文精确度"""
        if not contexts:
            return 0.0
        
        question_keywords = set(re.findall(r'[\u4e00-\u9fff]{2,}', question))
        
        if not question_keywords:
            return 0.5
        
        scores = []
        for ctx in contexts:
            ctx_keywords = set(re.findall(r'[\u4e00-\u9fff]{2,}', ctx[:500]))
            if ctx_keywords:
                overlap = len(question_keywords & ctx_keywords) / len(question_keywords)
                scores.append(min(overlap * 2, 1.0))
        
        return sum(scores) / len(scores) if scores else 0.0
    
    def _eval_context_recall(
        self,
        question: str,
        answer: str,
        contexts: List[str],
    ) -> float:
        """评估上下文召回率"""
        answer_keywords = set(re.findall(r'[\u4e00-\u9fff]{2,}', answer))
        
        if not answer_keywords:
            return 0.5
        
        all_context = " ".join(contexts)
        context_keywords = set(re.findall(r'[\u4e00-\u9fff]{2,}', all_context))
        
        if context_keywords:
            recall = len(answer_keywords & context_keywords) / len(answer_keywords)
            return min(recall * 1.2, 1.0)
        
        return 0.5


# 便捷函数
def evaluate_rag(
    question: str,
    answer: str,
    contexts: List[str],
    ground_truth: Optional[str] = None,
) -> Dict[str, float]:
    """评估RAG结果"""
    evaluator = RAGASEvaluator()
    sample = EvalSample(
        question=question,
        answer=answer,
        contexts=contexts,
        ground_truth=ground_truth,
    )
    result = evaluator.evaluate(sample)
    return result.to_dict()
