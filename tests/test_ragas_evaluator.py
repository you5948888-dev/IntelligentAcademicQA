"""app/evaluation/ragas_evaluator.py RAGAS风格评估器确定性单测。

纯逻辑模块，直接调用即可，无需外部依赖。
注意：关键词正则 [\u4e00-\u9fff]{2,} 会贪婪合并相邻汉字串，
因此上下文需用非汉字字符（如逗号）断开目标关键词，测试数据据此设计。
"""

from app.evaluation.ragas_evaluator import (
    EvalResult,
    EvalSample,
    RAGASEvaluator,
    evaluate_rag,
)


class TestEvalResult:
    def test_to_dict_rounds_to_4(self):
        result = EvalResult(
            faithfulness=0.123456,
            answer_relevancy=0.654321,
            context_precision=0.555555,
            context_recall=0.888888,
            overall_score=0.4321,
        )
        d = result.to_dict()
        assert d["faithfulness"] == 0.1235
        assert d["answer_relevancy"] == 0.6543
        assert d["context_precision"] == 0.5556
        assert d["context_recall"] == 0.8889
        assert d["overall_score"] == 0.4321


class TestEvaluate:
    def test_full_match_high_scores(self):
        evaluator = RAGASEvaluator()
        sample = EvalSample(
            question="学分要求",
            answer="学分要求",
            contexts=["毕业，学分要求"],
            ground_truth="学分要求",
        )
        result = evaluator.evaluate(sample)
        assert result.faithfulness == 1.0
        assert result.answer_relevancy == 1.0
        assert result.context_precision == 1.0
        assert result.context_recall == 1.0
        assert result.overall_score == 1.0

    def test_empty_contexts(self):
        evaluator = RAGASEvaluator()
        sample = EvalSample(
            question="奖学金标准",
            answer="最低160学分",
            contexts=[],
        )
        result = evaluator.evaluate(sample)
        assert result.faithfulness == 0.0
        assert result.context_precision == 0.0
        assert result.context_recall == 0.5  # 无上下文关键词时默认0.5
        assert 0.0 <= result.overall_score <= 1.0

    def test_irrelevant_context_low_precision(self):
        evaluator = RAGASEvaluator()
        sample = EvalSample(
            question="体育赛事安排",
            answer="体育赛事安排在下周举行",
            contexts=["计算机专业培养方案学分要求"],
        )
        result = evaluator.evaluate(sample)
        assert result.context_precision == 0.0
        assert result.answer_relevancy == 0.0  # 问题关键词与答案无重叠


class TestEvaluateBatch:
    def test_average_and_samples(self):
        evaluator = RAGASEvaluator()
        samples = [
            EvalSample(
                question="人工智能专业毕业学分要求",
                answer="人工智能专业最低160学分",
                contexts=["人工智能专业毕业要求最低160学分"],
            ),
            EvalSample(
                question="奖学金如何申请",
                answer="奖学金申请流程见学生手册",
                contexts=["奖学金申请需要提交申请表"],
            ),
        ]
        result = evaluator.evaluate_batch(samples)
        assert result["sample_count"] == 2
        assert len(result["samples"]) == 2
        average = result["average"]
        assert 0.0 <= average["overall_score"] <= 1.0
        assert all(
            key in average
            for key in ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
        )


class TestFaithfulness:
    def test_empty_contexts_zero(self):
        assert RAGASEvaluator()._eval_faithfulness("答案", []) == 0.0

    def test_number_and_keyword_match(self):
        evaluator = RAGASEvaluator()
        score = evaluator._eval_faithfulness(
            "160学分",
            ["毕业要求160学分"],
        )
        assert score == 1.0

    def test_no_numbers_still_keyword_match(self):
        evaluator = RAGASEvaluator()
        score = evaluator._eval_faithfulness("学分要求", ["学分要求"])
        assert score == 1.0

    def test_answer_without_keywords_defaults_to_one(self):
        # 答案无数值也无关键词 → 匹配度按1.0兜底
        evaluator = RAGASEvaluator()
        score = evaluator._eval_faithfulness("abc", ["毕业要求160学分"])
        assert score == 1.0


class TestAnswerRelevancy:
    def test_full_overlap(self):
        score = RAGASEvaluator()._eval_answer_relevancy("学分要求", "学分要求")
        assert score == 1.0

    def test_no_overlap_zero(self):
        score = RAGASEvaluator()._eval_answer_relevancy("体育赛事", "奖学金申请")
        assert score == 0.0

    def test_empty_question_keywords_default(self):
        score = RAGASEvaluator()._eval_answer_relevancy("abc", "答案")
        assert score == 0.5


class TestContextPrecision:
    def test_empty_contexts_zero(self):
        assert RAGASEvaluator()._eval_context_precision("问题", []) == 0.0

    def test_empty_question_keywords_default(self):
        assert RAGASEvaluator()._eval_context_precision("abc", ["上下文"]) == 0.5

    def test_no_overlap_zero(self):
        score = RAGASEvaluator()._eval_context_precision("体育赛事安排", ["计算机专业培养方案"])
        assert score == 0.0

    def test_context_without_cjk_skipped(self):
        score = RAGASEvaluator()._eval_context_precision("问题", ["abc 123"])
        assert score == 0.0


class TestContextRecall:
    def test_empty_answer_keywords_default(self):
        score = RAGASEvaluator()._eval_context_recall("问题", "123", ["上下文"])
        assert score == 0.5

    def test_empty_contexts_default(self):
        score = RAGASEvaluator()._eval_context_recall("问题", "人工智能专业", [])
        assert score == 0.5

    def test_all_keywords_recalled(self):
        evaluator = RAGASEvaluator()
        score = evaluator._eval_context_recall(
            "问题",
            "学分要求",
            ["毕业，学分要求"],
        )
        assert score == 1.0


class TestConvenience:
    def test_evaluate_rag(self):
        result = evaluate_rag(
            question="学分要求",
            answer="学分要求",
            contexts=["毕业，学分要求"],
            ground_truth="学分要求",
        )
        assert set(result) == {
            "faithfulness",
            "answer_relevancy",
            "context_precision",
            "context_recall",
            "overall_score",
        }
        assert result["overall_score"] == 1.0
