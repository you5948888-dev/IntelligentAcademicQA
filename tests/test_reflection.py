"""反思模块测试。"""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.reflection import AnswerEvaluator, ReflectionAgent, QualityLevel


class TestAnswerEvaluator:
    """答案评估器测试。"""
    
    def setup_method(self):
        """测试前准备。"""
        self.evaluator = AnswerEvaluator()
    
    def test_evaluate_good_answer(self):
        """测试评估好答案。"""
        result = self.evaluator.evaluate(
            query="人工智能专业毕业学分要求",
            answer="人工智能专业最低毕业学分要求为160学分，包含必修课120学分和选修课40学分。",
            contexts=["人工智能专业培养方案显示，最低毕业学分要求为160学分。"]
        )
        
        assert result.quality_score > 60
        assert result.quality_level in [QualityLevel.GOOD, QualityLevel.EXCELLENT]
    
    def test_evaluate_short_answer(self):
        """测试评估过短答案。"""
        result = self.evaluator.evaluate(
            query="人工智能专业毕业学分要求",
            answer="160",
            contexts=["人工智能专业最低毕业学分要求为160学分。"]
        )
        
        assert "答案过短" in result.issues
    
    def test_evaluate_negative_answer(self):
        """测试评估否定答案。"""
        result = self.evaluator.evaluate(
            query="人工智能专业毕业学分要求",
            answer="抱歉，我不知道这个问题的答案。",
            contexts=[]
        )
        
        assert result.quality_score < 60
        assert any("否定词" in issue for issue in result.issues)
    
    def test_evaluate_with_numbers(self):
        """测试包含数字的答案。"""
        result = self.evaluator.evaluate(
            query="学分要求是多少",
            answer="最低160学分",
            contexts=["毕业要求160学分"]
        )
        
        # 数字应该匹配
        assert result.quality_score > 50
    
    def test_quality_levels(self):
        """测试质量等级。"""
        assert self.evaluator._get_quality_level(95) == QualityLevel.EXCELLENT
        assert self.evaluator._get_quality_level(75) == QualityLevel.GOOD
        assert self.evaluator._get_quality_level(55) == QualityLevel.FAIR
        assert self.evaluator._get_quality_level(30) == QualityLevel.POOR


class TestReflectionAgent:
    """反思智能体测试。"""
    
    def setup_method(self):
        """测试前准备。"""
        self.agent = ReflectionAgent(auto_improve=False)
    
    def test_reflect_good_answer(self):
        """测试反思好答案。"""
        result = self.agent.reflect(
            query="学分要求",
            answer="人工智能专业最低160学分",
            contexts=["人工智能专业最低毕业学分要求为160学分。"],
            auto_improve=False
        )
        
        assert result.quality_score > 0
        assert not result.need_regenerate or result.quality_score < 60
    
    def test_reflect_poor_answer(self):
        """测试反思差答案。"""
        result = self.agent.reflect(
            query="学分要求",
            answer="不知道",
            contexts=[],
            auto_improve=False
        )
        
        assert result.need_regenerate
        assert len(result.suggestions) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
