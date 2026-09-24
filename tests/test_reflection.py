"""反思模块测试。"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.reflection import AnswerEvaluator, QualityLevel, ReflectionAgent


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
            contexts=["人工智能专业培养方案显示，最低毕业学分要求为160学分。"],
        )

        assert result.quality_score > 60
        assert result.quality_level in [QualityLevel.GOOD, QualityLevel.EXCELLENT]

    def test_evaluate_short_answer(self):
        """测试评估过短答案。"""
        result = self.evaluator.evaluate(
            query="人工智能专业毕业学分要求",
            answer="160",
            contexts=["人工智能专业最低毕业学分要求为160学分。"],
        )

        assert "答案过短" in result.issues

    def test_evaluate_negative_answer(self):
        """测试评估否定答案。"""
        result = self.evaluator.evaluate(
            query="人工智能专业毕业学分要求", answer="抱歉，我不知道这个问题的答案。", contexts=[]
        )

        assert result.quality_score < 60
        assert any("否定词" in issue for issue in result.issues)

    def test_evaluate_with_numbers(self):
        """测试包含数字的答案。"""
        result = self.evaluator.evaluate(
            query="学分要求是多少", answer="最低160学分", contexts=["毕业要求160学分"]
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
            auto_improve=False,
        )

        assert result.quality_score > 0
        assert not result.need_regenerate or result.quality_score < 60

    def test_reflect_poor_answer(self):
        """测试反思差答案。"""
        result = self.agent.reflect(
            query="学分要求", answer="不知道", contexts=[], auto_improve=False
        )

        assert result.need_regenerate
        assert len(result.suggestions) > 0


class TestExtractKeywords:
    """关键词抽取边界。"""

    def test_single_char_run(self):
        from app.reflection import _extract_keywords

        # 单汉字独立成段时直接收录。
        assert _extract_keywords("A好B") == {"好"}
        # 多字连续段按二元组切分。
        assert "要求" in _extract_keywords("学分要求")


class TestReflectionResult:
    """反思结果序列化。"""

    def test_to_dict(self):
        from app.reflection import ReflectionResult

        result = ReflectionResult(
            quality_score=80.0,
            quality_level=QualityLevel.GOOD,
            issues=["答案过短"],
            suggestions=["提供更多细节"],
            need_regenerate=False,
        )
        d = result.to_dict()
        assert d["quality_score"] == 80.0
        assert d["quality_level"] == "good"
        assert d["issues"] == ["答案过短"]
        assert d["has_improved"] is False

        result.improved_answer = "改进版"
        assert result.to_dict()["has_improved"] is True


class FakeLLM:
    """LLM桩：固定返回 response。"""

    def __init__(self, response):
        self.response = response

    def invoke(self, prompt):
        return self.response


class TestLlmEvaluation:
    """LLM评估路径（成功合并分数 / 失败回退规则分）。"""

    def test_evaluate_combines_llm_score(self, monkeypatch):
        from app.core import LLMFactory

        monkeypatch.setattr(
            LLMFactory, "get_llm", lambda: FakeLLM('{"score": 80, "issues": ["逻辑不清"]}')
        )
        evaluator = AnswerEvaluator()
        result = evaluator.evaluate(
            query="学分要求",
            answer="人工智能专业最低毕业学分要求为160学分，包含必修课120学分和选修课40学分。",
            contexts=["人工智能专业最低毕业学分要求为160学分。"],
        )
        # llm_score>0 → final = rule*0.4 + 80*0.6 = 100*0.4 + 48 = 88
        assert result.quality_score == pytest.approx(88.0)
        assert "逻辑不清" in result.issues

    def test_evaluate_llm_failure_falls_back_to_rule(self, monkeypatch):
        from app.core import LLMFactory

        class BoomLLM:
            def invoke(self, prompt):
                raise RuntimeError("llm down")

        monkeypatch.setattr(LLMFactory, "get_llm", lambda: BoomLLM())
        evaluator = AnswerEvaluator()
        result = evaluator.evaluate(
            query="学分要求",
            answer="人工智能专业最低毕业学分要求为160学分，包含必修课120学分和选修课40学分。",
            contexts=[],
        )
        # LLM 失败 → 仅使用规则分 100。
        assert result.quality_score == 100.0
        assert "逻辑不清" not in result.issues

    def test_evaluate_llm_garbage_response(self, monkeypatch):
        from app.core import LLMFactory

        monkeypatch.setattr(LLMFactory, "get_llm", lambda: FakeLLM("这不是JSON"))
        evaluator = AnswerEvaluator()
        result = evaluator.evaluate(
            query="学分要求",
            answer="人工智能专业最低毕业学分要求为160学分，包含必修课120学分和选修课40学分。",
            contexts=[],
        )
        assert result.quality_score == 100.0


class TestRuleEdgeCases:
    """规则评估边界。"""

    def test_long_answer_flagged(self):
        evaluator = AnswerEvaluator()
        result = evaluator.evaluate(query="学分要求", answer="人工" * 1100, contexts=[])
        assert "答案过长" in result.issues

    def test_underutilized_context_flagged(self):
        evaluator = AnswerEvaluator()
        answer = "学校历史悠久环境优美，师资力量雄厚，图书馆藏书丰富。"
        result = evaluator.evaluate(
            query="介绍一下学校", answer=answer, contexts=["人工智能专业培养方案"]
        )
        assert "未充分利用检索上下文" in result.issues


class TestImproveAnswer:
    """答案自动改进路径。"""

    def test_improves_when_regenerate_needed(self, monkeypatch):
        from app.core import LLMFactory

        improved = "这是改进后的答案，内容更完整，包含更多细节说明。"
        monkeypatch.setattr(LLMFactory, "get_llm", lambda: FakeLLM(improved))
        agent = ReflectionAgent(auto_improve=True)
        result = agent.reflect(query="学分要求", answer="不知道", contexts=[], auto_improve=True)
        assert result.need_regenerate
        assert result.improved_answer == improved

    def test_no_improve_when_disabled(self, monkeypatch):
        from app.core import LLMFactory

        monkeypatch.setattr(LLMFactory, "get_llm", lambda: FakeLLM("改进"))
        agent = ReflectionAgent(auto_improve=False)
        result = agent.reflect(query="学分要求", answer="不知道", contexts=[], auto_improve=False)
        assert result.need_regenerate
        assert result.improved_answer is None

    def test_improve_failure_returns_none(self, monkeypatch):
        from app.core import LLMFactory

        class Boom:
            def invoke(self, prompt):
                raise RuntimeError("llm down")

        monkeypatch.setattr(LLMFactory, "get_llm", lambda: Boom())
        agent = ReflectionAgent(auto_improve=True)
        result = agent.reflect(query="学分要求", answer="不知道", contexts=[])
        assert result.need_regenerate
        assert result.improved_answer is None


class TestReflectConvenience:
    """便捷函数。"""

    def test_reflect_answer(self):
        from app.reflection import reflect_answer

        result = reflect_answer(
            query="学分要求",
            answer="人工智能专业最低160学分。",
            contexts=[],
        )
        assert result.quality_score > 0
        assert isinstance(result.issues, list)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
