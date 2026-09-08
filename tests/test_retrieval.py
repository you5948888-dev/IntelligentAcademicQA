"""检索模块测试。"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.retrieval import (
    BM25Retriever,
    ContextCompressor,
    HybridRetriever,
    QueryRewriter,
    RetrievalResult,
)


class TestBM25Retriever:
    """BM25检索器测试。"""

    def setup_method(self):
        """测试前准备。"""
        self.retriever = BM25Retriever()

        # 构建测试索引
        documents = [
            ("doc1", "人工智能专业毕业学分要求为160学分"),
            ("doc2", "计算机科学与技术专业培养方案"),
            ("doc3", "奖学金申请条件包括成绩优秀"),
            ("doc4", "人工智能专业主要课程包括机器学习"),
        ]
        self.retriever.build_index(documents)

    def test_build_index(self):
        """测试构建索引。"""
        assert self.retriever.doc_count == 4
        assert len(self.retriever.idf) > 0

    def test_search(self):
        """测试检索。"""
        results = self.retriever.search("人工智能专业", top_k=2)

        assert len(results) > 0
        assert results[0].source in ["doc1", "doc4"]

    def test_tokenize(self):
        """测试分词。"""
        tokens = self.retriever._tokenize("人工智能专业")

        assert "人工" in tokens
        assert "智能" in tokens
        assert "人工智" in tokens or "智能专" in tokens

    def test_search_no_results(self):
        """测试无结果检索。"""
        results = self.retriever.search("完全无关的查询xyz", top_k=5)

        # 应该返回空或低分结果
        assert len(results) == 0 or all(r.score < 0.1 for r in results)


class TestHybridRetriever:
    """混合检索器测试。"""

    def setup_method(self):
        """测试前准备。"""
        self.retriever = HybridRetriever(
            vector_weight=0.6,
            bm25_weight=0.3,
            lexical_weight=0.1,
        )

        documents = [
            ("doc1", "人工智能专业毕业学分要求"),
            ("doc2", "计算机专业培养方案"),
        ]
        self.retriever.build_index(documents)

    def test_search_without_vector(self):
        """测试无向量检索。"""
        results = self.retriever.search("人工智能", top_k=2)

        assert len(results) > 0

    def test_search_with_vector(self):
        """测试带向量检索。"""
        vector_results = [
            RetrievalResult(
                content="人工智能专业",
                score=0.9,
                source="doc1",
            )
        ]

        results = self.retriever.search(
            "人工智能",
            vector_results=vector_results,
            top_k=2,
        )

        assert len(results) > 0
        # 向量检索的结果应该有较高分数
        assert any(r.source == "doc1" for r in results)


class TestQueryRewriter:
    """查询改写器测试。"""

    def setup_method(self):
        """测试前准备。"""
        self.rewriter = QueryRewriter()

    def test_expand_query(self):
        """测试扩展查询。"""
        queries = self.rewriter.rewrite("学分要求", method="expand")

        assert len(queries) > 0
        assert "学分要求" in queries

    def test_synonym替换(self):
        """测试同义词替换。"""
        queries = self.rewriter.rewrite("课程要求", method="synonym")

        assert len(queries) > 0

    def test_reduce_query(self):
        """测试精简查询。"""
        queries = self.rewriter.rewrite("我想知道人工智能专业的学分要求是什么", method="reduce")

        assert len(queries) > 0

    def test_generate_multi_queries(self):
        """测试生成多查询。"""
        queries = self.rewriter.generate_multi_queries("学分要求", num=3)

        assert len(queries) <= 3
        assert len(queries) > 0


class TestContextCompressor:
    """上下文压缩器测试。"""

    def setup_method(self):
        """测试前准备。"""
        self.compressor = ContextCompressor()

    def test_compress(self):
        """测试压缩。"""
        results = [
            RetrievalResult(content="人工智能专业学分要求160", score=0.9, source="doc1"),
            RetrievalResult(content="人工智能专业学分要求160", score=0.8, source="doc2"),  # 重复
            RetrievalResult(content="计算机专业培养方案", score=0.7, source="doc3"),
        ]

        compressed = self.compressor.compress(results, "人工智能", max_tokens=100)

        # 应该去重
        assert len(compressed) < len(results)

    def test_compress_empty(self):
        """测试空压缩。"""
        compressed = self.compressor.compress([], "查询", max_tokens=100)

        assert len(compressed) == 0

    def test_deduplicate(self):
        """测试去重。"""
        results = [
            RetrievalResult(content="相同内容测试", score=0.9, source="doc1"),
            RetrievalResult(content="相同内容测试", score=0.8, source="doc2"),
        ]

        unique = self.compressor._deduplicate(results)

        assert len(unique) == 1


def test_extract_sources_deduplicates_same_location():
    """溯源提取对同一定位键（学院+专业+文件+页码）去重。"""
    from langchain_core.documents import Document

    from retrieval.formatting import extract_sources

    base = {"college": "计算机学院", "major": "软件工程", "source_file": "学分.md", "page": 3}
    docs = [
        Document(page_content="第一块内容", metadata=dict(base)),
        Document(page_content="第二块内容", metadata=dict(base)),
        Document(page_content="第三块内容", metadata=dict(base, page=4)),
    ]

    sources = extract_sources(docs)

    # 前两条同定位键只保留一条，第三条不同页保留 → 共 2 条。
    assert len(sources) == 2
    pages = {s["page"] for s in sources}
    assert pages == {"3", "4"}
    assert sources[0]["snippet"].startswith("第一块内容")


def test_enhancements_fallback_on_non_runnable_llm():
    """检索增强阶段在 LLM 不是 langchain Runnable 时优雅回退，而不是让整条检索崩掉。

    覆盖本机曾出现的真实缺陷：LCEL 装配（prompt | llm）放在 try 之外，一旦拿到
    非 Runnable 的 llm 对象（如 openai 原生 client），改写/意图/Multi-Query/HyDE
    就会直接抛错，使整站问答在特定模型配置下崩溃。
    """
    from retrieval.intent import classify_intent_cached
    from retrieval.query_expansion import (
        generate_hyde_document_cached,
        generate_multi_queries_cached,
        rephrase_query_cached,
    )

    bogus = object()  # 非 langchain Runnable
    query = "非运行可用的回归测试问题"

    # 问题改写回退到原问题。
    rewritten = rephrase_query_cached({"query": query, "history": []}, bogus)
    assert rewritten == query

    # Multi-Query 保留规则扩展的查询，不依赖 LLM 补充。
    queries = generate_multi_queries_cached(query, bogus, True)
    assert query in queries, queries

    # HyDE 在模型不可用时返回 None（关闭向量增强）。
    assert generate_hyde_document_cached(query, bogus, True) is None

    # 意图识别回退到规则分类。
    intent = classify_intent_cached(query, bogus)
    assert intent and "retrieval_focus" in intent


def test_common_keywords_cover_exam_policy():
    """考试/证书授予类话题应限定全校通用，而不是被专业词钉在单个培养方案上。"""
    from retrieval.constants import COMMON_KEYWORDS
    from retrieval.intent import extract_major_filter

    # 词表补齐后，此类事务词必须存在（防回退）。
    assert "四级" in COMMON_KEYWORDS and "缓考" in COMMON_KEYWORDS
    assert "补考" in COMMON_KEYWORDS and "重修" in COMMON_KEYWORDS

    # “英语四级没过影响毕业吗”中“英语”是语种而非专业意图，必须按事务走全校通用。
    flt = extract_major_filter("英语四级没过影响毕业吗")
    assert flt == {"college": {"$eq": "全校通用"}}, flt


def test_extract_major_filter_branches():
    """专业/全校/上传/专升本各分支的检索范围定向正确（无模型，纯规则）。"""
    from retrieval.intent import extract_major_filter

    # 专升本优先于专业词：即使同时出现“专升本 + 计算机”。
    assert extract_major_filter("专升本的计算机专业课程") == {"college": {"$eq": "专升本"}}
    # 全校通用事务词（缓考/奖学金）。
    assert extract_major_filter("缓考怎么申请") == {"college": {"$eq": "全校通用"}}
    assert extract_major_filter("奖学金的评定标准") == {"college": {"$eq": "全校通用"}}
    # 专业词按最长匹配：计算机科学与技术 优先于 计算机。
    assert extract_major_filter("计算机科学与技术的培养方案") == {
        "major": {"$eq": "计算机科学与技术专业培养方案"}
    }
    assert extract_major_filter("人工智能毕业学分要求") == {
        "major": {"$eq": "人工智能专业培养方案"}
    }
    # 上传文件关键词。
    assert extract_major_filter("我上传的文件里有相关内容") == {"college": {"$eq": "用户上传"}}
    # 无任何关键词 → 不限范围。
    assert extract_major_filter("你好") is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
