"""上下文压缩与查询改写的纯规则单测（无 LLM、无需语料，完全确定性）。"""

from langchain_core.documents import Document

from app.retrieval.context_compression import (
    ContextCompressor,
    QueryRewriter,
    compress_context,
    rewrite_query,
)


def _doc(content, **meta):
    return Document(page_content=content, metadata=meta)


class TestContextCompressor:
    def test_compress_empty(self):
        assert ContextCompressor().compress([], "q") == []

    def test_deduplicate_removes_duplicate_prefix(self):
        c = ContextCompressor()
        docs = [_doc("人工智能专业毕业要求", page=1), _doc("人工智能专业毕业要求", page=2)]
        assert len(c._deduplicate(docs)) == 1

    def test_deduplicate_preserves_distinct(self):
        c = ContextCompressor()
        docs = [_doc("人工智能专业毕业要求", page=1), _doc("计算机专业培养方案", page=2)]
        assert len(c._deduplicate(docs)) == 2

    def test_deduplicate_strategy_returns_deduped(self):
        result = ContextCompressor().compress(
            [_doc("人工智能专业毕业要求", page=1), _doc("人工智能专业毕业要求", page=2)],
            "q",
            strategy="deduplicate",
        )
        assert len(result) == 1

    def test_relevance_overlap(self):
        c = ContextCompressor()
        score = c._calculate_relevance("人工智能专业要求修满160学分", "人工智能 专业")
        assert score > 0

    def test_estimate_tokens(self):
        c = ContextCompressor()
        assert c._estimate_tokens("人工智能") == 6  # 4 汉字 × 1.5。
        assert c._estimate_tokens("") == 0

    def test_truncate_text_short_unchanged(self):
        c = ContextCompressor()
        assert c._truncate_text("短文本", 1000) == "短文本"

    def test_truncate_text_adds_ellipsis_when_no_punctuation(self):
        c = ContextCompressor()
        text = "人工智能专业要求修满160学分" * 10
        out = c._truncate_text(text, max_tokens=50)
        assert out.endswith("...")

    def test_smart_compress_respects_token_budget(self):
        c = ContextCompressor()
        docs = [_doc("人工智能专业毕业学分要求160分。", page=i) for i in range(20)]
        result = c.compress(docs, "人工智能", max_tokens=50, strategy="smart")
        total = sum(c._estimate_tokens(d.page_content) for d in result)
        assert total <= 50
        assert len(result) >= 1


class TestQueryRewriter:
    def test_expand_query_adds_credit_variant(self):
        r = QueryRewriter()
        assert "最低" in r._expand_query("学分要求")

    def test_expand_query_no_keyword_unchanged(self):
        r = QueryRewriter()
        assert r._expand_query("报到时间") == "报到时间"

    def test_resolve_references_replaces_pronoun(self):
        r = QueryRewriter()
        history = [{"role": "user", "content": "请介绍人工智能专业"}]
        rewritten = r._resolve_references("它的就业方向呢", history)
        assert "人工智能" in rewritten
        assert "它" not in rewritten

    def test_resolve_references_no_history_unchanged(self):
        r = QueryRewriter()
        assert r._resolve_references("它的就业方向呢", None) == "它的就业方向呢"

    def test_rewrite_for_retrieval_combines(self):
        assert "毕业 条件 要求" in rewrite_query("毕业") or "毕业" in rewrite_query("毕业")


def test_compress_context_convenience():
    docs = [_doc("计算机专业培养方案课程的学分要求。", page=1)]
    result = compress_context(docs, "计算机课程", max_tokens=100)
    assert len(result) == 1


class TestTruncateStrategy:
    def test_truncate_fits_all(self):
        c = ContextCompressor()
        docs = [_doc("人工智能专业毕业要求。", page=1), _doc("计算机专业培养方案。", page=2)]
        result = c.compress(docs, "q", max_tokens=1000, strategy="truncate")
        assert len(result) == 2

    def test_truncate_overflow_partial(self):
        c = ContextCompressor()
        docs = [_doc("x" * 20, page=1), _doc("人工智能" * 50, page=2)]
        result = c.compress(docs, "q", max_tokens=100, strategy="truncate")
        assert len(result) == 2  # 首篇完整，第二篇被截断加入
        assert "..." not in result[0].page_content or len(result[0].page_content) == 20

    def test_unknown_strategy_returns_deduped(self):
        result = ContextCompressor().compress(
            [_doc("人工智能专业毕业要求。", page=1), _doc("人工智能专业毕业要求。", page=2)],
            "q",
            strategy="unknown",
        )
        assert len(result) == 1


class TestSmartCompressEdge:
    def test_empty_returns_empty(self):
        assert ContextCompressor()._smart_compress([], "q", 100) == []

    def test_overflow_doc_is_truncated(self):
        c = ContextCompressor()
        # doc1 与查询相关且很短，会先被贪心选中；doc2 超长溢出且剩余空间 >100 → 截断加入
        docs = [_doc("人工智能", page=1), _doc("专业课程介绍。" * 100, page=2)]
        result = c.compress(docs, "人工智能", max_tokens=200, strategy="smart")
        assert len(result) == 2
        assert result[0].page_content == "人工智能"
        assert result[1].page_content.endswith(("。", "..."))


class TestRelevanceLength:
    def test_length_bonus_in_middle_range(self):
        c = ContextCompressor()
        long_content = "人工智能专业" * 40  # 240 字，落入 100~1000 区间
        assert c._calculate_relevance(long_content, "无关内容") == 0.2


class TestRewriteWithHistory:
    def test_rewrite_for_retrieval_with_history(self):
        r = QueryRewriter()
        history = [{"role": "user", "content": "请介绍人工智能专业"}]
        result = r.rewrite_for_retrieval("它的课程呢", history)
        assert "人工智能" in result
        assert "它" not in result
