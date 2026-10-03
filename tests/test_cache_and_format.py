"""检索缓存层与结果格式化的纯逻辑单测（确定性、无外部依赖）。"""

import json
import time
import uuid

from langchain_core.documents import Document

from rag.retrieval.cache_manager import LayeredTTLCache, build_cache_key
from rag.retrieval.formatting import (
    build_debug_payload,
    build_source_summary,
    extract_sources,
    format_docs,
)


def _new_cache(memory_ttl=600, disk_ttl=0, maxsize=16):
    """构造一个使用唯一名字的缓存，避免跨用例磁盘路径互相污染。"""
    name = f"test_{uuid.uuid4().hex[:8]}"
    return LayeredTTLCache(name, maxsize=maxsize, memory_ttl=memory_ttl, disk_ttl=disk_ttl)


class TestLayeredTTLCache:
    def test_memory_hit_miss_stats(self):
        cache = _new_cache()
        try:
            assert cache.get("k") is None
            cache.set("k", {"answer": 42})
            assert cache.get("k") == {"answer": 42}
            stats = cache.stats()
            assert stats["misses"] == 1
            assert stats["hits"] == 1
            assert stats["hit_rate"] == 0.5
        finally:
            cache.clear()

    def test_lru_eviction(self):
        cache = _new_cache(maxsize=2)
        try:
            cache.set("a", 1)
            cache.set("b", 2)
            cache.get("a")  # 把 a 提到最近使用。
            cache.set("c", 3)  # 触发淘汰最久未用 → b。
            assert cache.get("b") is None
            assert cache.get("a") == 1
            assert cache.get("c") == 3
        finally:
            cache.clear()


def test_disk_roundtrip_shared_name():
    """同等参数下，磁盘缓存能让服务重启后的新进程命中。"""
    name = f"test_disk_{uuid.uuid4().hex[:8]}"
    a = LayeredTTLCache(name, maxsize=16, memory_ttl=600, disk_ttl=3600)
    try:
        a.set("key", "value")
        b = LayeredTTLCache(name, maxsize=16, memory_ttl=600, disk_ttl=3600)
        assert b.get("key") == "value"
        assert b.stats()["disk_hits"] >= 1
    finally:
        a.clear()


def test_expired_disk_entry_removed_on_miss():
    """磁盘缓存过期后被清除并计入 miss。"""
    name = f"test_exp_{uuid.uuid4().hex[:8]}"
    cache = LayeredTTLCache(name, maxsize=16, memory_ttl=600, disk_ttl=3600)
    try:
        path = cache._cache_file("old")
        path.write_text(
            json.dumps({"expires_at": time.time() - 10, "value": "x"}), encoding="utf-8"
        )
        assert cache.get("old") is None
        assert not path.exists()  # 过期文件被删除。
        assert cache.stats()["misses"] == 1
    finally:
        cache.clear()


def test_build_cache_key_deterministic_and_order_free():
    """同一组参数生成稳定哈希键；dict 顺序不影响结果。"""
    k1 = build_cache_key("intent", "计算机专业")
    k2 = build_cache_key("intent", "计算机专业")
    assert k1 == k2
    assert len(k1) == 64
    # dict 键顺序不同 → 同结果。
    assert build_cache_key("q", {"a": 1, "b": 2}) == build_cache_key("q", {"b": 2, "a": 1})


class TestFormatting:
    def _doc(self, content, **meta):
        return Document(page_content=content, metadata=meta)

    def test_format_docs_skips_short_and_labels_table(self):
        doc_text = self._doc(
            "计算机科学与技术专业培养方案要求修满160学分。",
            college="计算",
            major="计科",
            source_file="cs.md",
            page=5,
            doc_type="text",
        )
        doc_table = self._doc(
            "计算机专业人才培养方案模板表格示例内容。",
            college="计算",
            major="计科",
            source_file="t.md",
            page=1,
            doc_type="table",
        )
        doc_short = self._doc("太短", source_file="s.md")
        out = format_docs([doc_short, doc_table, doc_text])
        # 短内容被跳过。
        assert "太短" not in out
        assert "【证据 1】" in out
        assert "文本证据" in out
        assert "表格证据" in out
        assert "【证据 2】" in out

    def test_extract_sources_dedups_key(self):
        base = {
            "college": "学院A",
            "major": "专业A",
            "source_file": "f.md",
            "page": 2,
            "doc_type": "text",
        }
        docs = [
            self._doc("第一段内容", **base),
            self._doc("第二段内容", **base),  # 同定位键，去重。
            self._doc("第三段内容", **{**base, "page": 3}),
        ]
        sources = extract_sources(docs)
        assert len(sources) == 2
        assert sorted(int(s["page"]) for s in sources) == [2, 3]

    def test_build_source_summary_dedup_and_fallback(self):
        d1 = self._doc("x", college="院A", major="专A", source_file="a.md")
        d2 = self._doc("y", college="院A", major="专A", source_file="a.md")
        assert build_source_summary([d1, d2]).count("院A-专A") == 1
        assert build_source_summary([]) == "无"

    def test_build_debug_payload_slices_and_fields(self):
        candidate = {
            "document": self._doc(
                "片段内容", college="院", major="专", source_file="f.md", page=1, doc_type="text"
            ),
            "final_score": 1.2,
            "vector_score": 0.6,
            "score_breakdown": [],
        }
        payload = build_debug_payload(
            query="q",
            rewritten_query="qr",
            intent_info={"intent": "policy_lookup"},
            where_filter=None,
            queries_used=["q"],
            hyde_text=None,
            search_type="hybrid",
            top_candidates=[candidate],
        )
        assert payload["original_query"] == "q"
        assert payload["intent"]["intent"] == "policy_lookup"
        assert len(payload["hybrid_hits"]) == 1
        assert payload["hybrid_hits"][0]["final_score"] == 1.2
        assert payload["hybrid_hits"][0]["snippet"] == "片段内容"
