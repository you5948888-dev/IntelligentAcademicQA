"""检索融合/加分/过滤的纯规则单测（无向量库、无模型，完全确定性）。

锁定 `retrieval/search.py` 中不依赖 Chroma/文案语料的关键逻辑：
BM25 分词、去重签名、范围过滤、意图提示、元数据/字段加分、对比查询构造、
均衡选择与混合候选的缓存序列化往返。
"""

import pytest
from langchain_core.documents import Document

from retrieval.constants import MAJOR_KEYWORD_MAP
from retrieval.search import (
    balanced_comparison_selection,
    build_comparison_queries,
    deduplicate_documents,
    deserialize_hybrid_hit,
    detect_query_hints,
    document_signature,
    field_boost,
    lexical_overlap_score,
    match_scope_filter,
    metadata_boost,
    serialize_hybrid_hit,
    tokenize_for_bm25,
)


def _doc(content="", **meta):
    return Document(page_content=content, metadata=meta or {"source_file": "x.pdf", "page": 1})


class TestTokenize:
    def test_bigrams_and_singles(self):
        tokens = tokenize_for_bm25("人工智能专业")
        assert "智能" in tokens
        assert "专业" in tokens
        # 单个汉字也应保留。
        assert "人" in tokens

    def test_empty(self):
        assert tokenize_for_bm25("") == []


class TestDedup:
    def test_signature_stable(self):
        a = _doc("同一片段内容", source_file="x.pdf", page=2)
        b = _doc("同一片段内容", source_file="x.pdf", page=2)
        assert document_signature(a) == document_signature(b)

    def test_signature_changes_with_page(self):
        a = _doc("同一片段内容", source_file="x.pdf", page=1)
        b = _doc("同一片段内容", source_file="x.pdf", page=2)
        assert document_signature(a) != document_signature(b)

    def test_dedup_removes_duplicates(self):
        docs = [
            _doc("七月放暑假卡片内容甲", source_file="a.pdf", page=1),
            _doc("七月放暑假卡片内容甲", source_file="a.pdf", page=1),
            _doc("七月放暑假卡片内容乙", source_file="a.pdf", page=1),
        ]
        assert len(deduplicate_documents(docs)) == 2


class TestScopeFilter:
    def test_none_passes(self):
        assert match_scope_filter({}, None) is True

    def test_eq_ne_in(self):
        assert match_scope_filter({"college": "全校通用"}, {"college": {"$eq": "全校通用"}})
        assert not match_scope_filter({"college": "全校通用"}, {"college": {"$ne": "全校通用"}})
        assert match_scope_filter(
            {"major": "人工智能"}, {"major": {"$in": ["人工智能", "软件工程"]}}
        )
        assert not match_scope_filter({"major": "英语"}, {"major": {"$in": ["人工智能"]}})

    def test_and_and_or(self):
        where = {
            "$and": [
                {"college": {"$eq": "全校通用"}},
                {"$or": [{"major": {"$eq": "人工智能"}}, {"major": {"$eq": ""}}]},
            ]
        }
        assert match_scope_filter({"college": "全校通用", "major": "人工智能"}, where)
        assert not match_scope_filter({"college": "全校通用", "major": "别的东西"}, where)

    def test_simple_equality(self):
        assert match_scope_filter({"a": 1}, {"a": 1})
        assert not match_scope_filter({"a": 2}, {"a": 1})


class TestHints:
    def test_detects_comparison_majors(self):
        hints = detect_query_hints("人工智能和软件工程哪个好")
        assert "人工智能" in hints["mentioned_majors"]
        assert "软件工程" in hints["mentioned_majors"]
        assert hints["is_comparison"] is True

    def test_detects_page_location(self):
        hints = detect_query_hints("哪一页有学分要求")
        assert hints["asks_page"] is True
        assert hints["needs_toc_bias"] is True

    def test_detects_table_bias(self):
        assert detect_query_hints("学分占比要求")["needs_table_bias"] is True


class TestBoosts:
    def test_metadata_handbook(self):
        score, reasons = metadata_boost(
            _doc(college="全校通用", major="", source_category="text"),
            {"retrieval_focus": "handbook", "mentioned_majors": [], "mentioned_scope": "unknown"},
            {"mentioned_majors": []},
        )
        assert score == pytest.approx(0.18)
        assert "命中手册域" in reasons

    def test_metadata_major_matched(self):
        score, _ = metadata_boost(
            _doc(college="", major="人工智能专业培养方案", source_category="major"),
            {
                "retrieval_focus": "major",
                "mentioned_majors": ["人工智能"],
                "mentioned_scope": "unknown",
            },
            {"mentioned_majors": ["人工智能"]},
        )
        # 命中专业方案域 0.12 + 命中专业元数据 0.18。
        assert score == pytest.approx(0.30)

    def test_field_table_boost(self):
        score, reasons = field_boost(
            "学分要求",
            _doc("学分学时占比内容", doc_type="table", source_file="s.txt", major=""),
            {"needs_table_bias": True, "needs_toc_bias": False, "mentioned_majors": []},
        )
        assert score == pytest.approx(0.12)
        assert "表格字段加权" in reasons


class TestComparisonQueries:
    def test_single_major_single_query(self):
        queries = build_comparison_queries("人工智能就业", ["人工智能"])
        assert len(queries) == 1

    def test_multiple_majors_generates_per_major(self):
        queries = build_comparison_queries("人工智能和软件工程的区别", ["人工智能", "软件工程"])
        assert len(queries) == 3
        # 前两条为各专业定向检索，末条为综合查询。
        assert queries[0][0].startswith("人工智能")
        assert queries[0][1] == {
            "$and": [
                {"major": {"$eq": MAJOR_KEYWORD_MAP["人工智能"]}},
                {"college": {"$ne": "专升本"}},
            ]
        }
        assert queries[1][0].startswith("软件工程")
        assert queries[2][0].startswith("人工智能和软件工程的区别")


class TestBalancedSelection:
    def test_each_major_kept(self):
        docs = [
            _doc("a", major="人工智能专业培养方案", source_file="s.pdf", page=1),
            _doc("b", major="软件工程专业培养方案", source_file="s.pdf", page=2),
            _doc("c", major="英语专业培养方案", source_file="s.pdf", page=3),
        ]
        selected = balanced_comparison_selection(docs, ["人工智能", "软件工程"], top_k=2)
        majors = [str(d.metadata["major"]) for d in selected]
        assert any("人工智能" in m for m in majors)
        assert any("软件工程" in m for m in majors)
        assert len(selected) <= 2


class TestRoundTrip:
    def test_serialize_deserialize_preserves_doc(self):
        hit = {
            "signature": "sig-1",
            "document": _doc("内容甲", source_file="a.pdf", page=3),
            "vector_score": 0.9,
            "bm25_score": 0.5,
            "lexical_score": 0.4,
            "metadata_boost": 0.2,
            "field_boost": 0.1,
            "score_breakdown": ["a", "b"],
            "final_score": 2.1,
        }
        back = deserialize_hybrid_hit(serialize_hybrid_hit(hit))
        assert back["document"].page_content == "内容甲"
        assert back["document"].metadata["source_file"] == "a.pdf"
        assert back["score_breakdown"] == ["a", "b"]
        assert back["final_score"] == 2.1


def test_lexical_overlap_scores():
    assert lexical_overlap_score("人工智能专业", "人工智能专业好") == 1.0
    assert lexical_overlap_score("", "任意") == 0.0
