"""RAG评估测试。"""

import pytest
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.evaluation import RAGEvaluator, EvalSample, evaluate_rag


class TestRAGEvaluator:
    """RAG评估器测试。"""
    
    def setup_method(self):
        """测试前准备。"""
        self.evaluator = RAGEvaluator()
    
    def test_context_relevancy(self):
        """测试上下文相关性评估。"""
        query = "人工智能专业毕业学分要求"
        contexts = [
            "人工智能专业最低毕业学分要求为160学分。",
            "今天天气很好。",  # 不相关
        ]
        
        score = self.evaluator._eval_context_relevancy(query, contexts)
        
        # 第一个上下文应该有高相关性
        assert score > 0.3
    
    def test_context_precision(self):
        """测试上下文精确度评估。"""
        query = "学分要求"
        contexts = [
            "人工智能专业最低160学分。",
            "计算机专业最低160学分。",
            "无关内容。",
        ]
        
        score = self.evaluator._eval_context_precision(query, contexts)
        assert 0 <= score <= 1
    
    def test_faithfulness(self):
        """测试忠实度评估。"""
        answer = "人工智能专业最低160学分"
        contexts = [
            "人工智能专业毕业要求最低160学分，包含必修课和选修课。",
        ]
        
        score = self.evaluator._eval_faithfulness(answer, contexts)
        assert score > 0.5  # 数字应该匹配
    
    def test_answer_relevancy(self):
        """测试答案相关性评估。"""
        query = "人工智能专业毕业学分要求"
        answer = "人工智能专业最低160学分"
        
        score = self.evaluator._eval_answer_relevancy(query, answer)
        assert score > 0.3
    
    def test_correctness(self):
        """测试正确性评估。"""
        answer = "最低160学分"
        ground_truth = "160学分"
        
        score = self.evaluator._eval_correctness(answer, ground_truth)
        assert score > 0.8  # 数字匹配
    
    def test_evaluate_single(self):
        """测试单样本评估。"""
        result = self.evaluator.evaluate(
            query="人工智能专业学分要求",
            answer="最低160学分",
            contexts=["人工智能专业最低毕业学分要求为160学分。"],
            ground_truth="160学分"
        )
        
        assert result.overall_score > 0
        assert 0 <= result.context_relevancy <= 1
        assert 0 <= result.faithfulness <= 1
    
    def test_evaluate_batch(self):
        """测试批量评估。"""
        samples = [
            EvalSample(
                query="人工智能专业学分要求",
                answer="最低160学分",
                contexts=["人工智能专业最低毕业学分要求为160学分。"],
                ground_truth="160学分"
            ),
            EvalSample(
                query="计算机专业学分要求",
                answer="最低160学分",
                contexts=["计算机专业最低毕业学分要求为160学分。"],
            ),
        ]
        
        result = self.evaluator.evaluate_batch(samples)
        
        assert result["sample_count"] == 2
        assert "average_scores" in result
    
    def test_convenience_function(self):
        """测试便捷函数。"""
        result = evaluate_rag(
            query="学分要求",
            answer="160学分",
            contexts=["最低160学分"],
        )
        
        assert "overall_score" in result


class TestEvalResult:
    """评估结果测试。"""
    
    def test_to_dict(self):
        """测试转换为字典。"""
        result = EvalResult(
            context_relevancy=0.8,
            faithfulness=0.9,
            overall_score=0.85,
        )
        
        d = result.to_dict()
        
        assert d["retrieval"]["context_relevancy"] == 0.8
        assert d["generation"]["faithfulness"] == 0.9
        assert d["overall_score"] == 0.85


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
