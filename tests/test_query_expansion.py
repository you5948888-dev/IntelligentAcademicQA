"""查询改写与扩展的纯规则单测（无 LLM、确定性）。"""

from rag.retrieval.query_expansion import (
    generate_hyde_document,
    generate_hyde_document_cached,
    generate_multi_queries,
    rephrase_query,
    rephrase_query_cached,
)


class TestMultiQueryRules:
    def test_first_query_is_original(self):
        queries = generate_multi_queries("计算机专业学分要求", None, False)
        assert queries[0] == "计算机专业学分要求"

    def test_rule_expansion_covers_common_variants(self):
        queries = generate_multi_queries("人工智能培养方案学分要求", None, False)
        assert "人工智能培养方案课程学分要求" in queries  # “学分”→“课程学分”
        assert any(q.endswith("的依据是什么") for q in queries)

    def test_rule_expansion_dedups(self):
        queries = generate_multi_queries("毕业要求", None, False)
        assert len(queries) == len(set(queries))

    def test_capped_at_four(self):
        queries = generate_multi_queries("专业培养方案学分要求", None, True)
        assert len(queries) <= 4
        assert len(queries) > 0

    def test_enable_without_llm_is_safe(self):
        # 打开开关但没有模型时，不崩溃且保留规则扩展结果。
        queries = generate_multi_queries("奖学金申请条件", None, True)
        assert len(queries) >= 1


class TestRephraseFallback:
    def test_fallback_returns_normalized_query(self):
        # 非 Runnable 的 llm 应优雅回退到原始问题，而非抛异常。
        from rag.retrieval.intent import normalize_query

        data = {
            "query": "  它的学分   要求  ",
            "history": [{"role": "user", "content": "人工智能"}],
        }
        assert rephrase_query(data, object()) == normalize_query(data["query"])

    def test_cached_fallback(self):
        from rag.retrieval.cache_manager import QUERY_REWRITE_CACHE

        try:
            data = {"query": "毕业论文要求", "history": []}
            assert rephrase_query_cached(data, object()) == "毕业论文要求"
        finally:
            QUERY_REWRITE_CACHE.clear()


class TestHydeGuard:
    def test_disabled_returns_none(self):
        assert generate_hyde_document("学分要求", object(), False) is None
        assert generate_hyde_document_cached("学分要求", object(), False) is None

    def test_no_llm_returns_none(self):
        assert generate_hyde_document("学分要求", None, True) is None
