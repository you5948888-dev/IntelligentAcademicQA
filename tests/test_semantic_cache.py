"""语义缓存模块的确定性单测。"""

import pytest

from app.core.semantic_cache import CacheWarmer, SemanticCache


class TestSemanticCache:
    def test_exact_hit(self):
        cache = SemanticCache()
        cache.set("人工智能学分要求", [1.0], "160学分", {"source": "方案"})
        answer, meta = cache.get("人工智能学分要求", [1.0])
        assert answer == "160学分"
        assert meta == {"source": "方案"}
        assert cache.hits == 1
        assert cache.misses == 0

    def test_key_is_case_whitespace_insensitive(self):
        cache = SemanticCache()
        cache.set(" 人工智能 ", [1.0], "答案")
        # 大小写与首尾空白不影响精确命中。
        assert cache._hash_query("ai") == cache._hash_query(" AI ")
        assert cache.get("人工智能", [1.0])[0] == "答案"

    def test_semantic_similar_hit(self):
        cache = SemanticCache(capacity=10, similarity_threshold=0.8)
        cache.set("人工智能毕业学分", [1.0, 0.0, 0.0], "160学分")
        # 指向同一方向的查询向量应语义命中。
        answer, _ = cache.get("人工智能毕业要求学分是多少", [0.9, 0.1, 0.0])
        assert answer == "160学分"
        assert cache.semantic_hits == 1

    def test_miss_when_unrelated(self):
        cache = SemanticCache(similarity_threshold=0.99)
        cache.set("人工智能毕业学分", [1.0, 0.0], "160学分")
        assert cache.get("食堂营业时间", [0.0, 1.0]) is None
        assert cache.misses == 1

    def test_set_readds_update(self):
        cache = SemanticCache()
        cache.set("q", [1.0], "旧")
        cache.set("q", [1.0], "新")
        assert cache.get("q", [1.0])[0] == "新"

    def test_capacity_evicts_oldest(self):
        cache = SemanticCache(capacity=2)
        cache.set("a", [1.0, 0.0], "1")
        cache.set("b", [0.0, 1.0], "2")
        cache.set("c", [0.0, 1.0], "3")  # 淘汰 a
        assert cache._hash_query("a") not in cache.cache
        # 用不同方向向量查询 a，不与 b/c 产生语义命中 → 返回 None。
        assert cache.get("a", [1.0, 0.0]) is None

    def test_delete(self):
        cache = SemanticCache()
        cache.set("q", [1.0], "a")
        assert cache.delete("q") is True
        assert cache.delete("q") is False

    def test_clear_resets_stats(self):
        cache = SemanticCache()
        cache.set("q", [1.0], "a")
        cache.get("q", [1.0])
        cache.clear()
        assert cache.cache == {}
        assert cache.get_stats()["hits"] == 0

    def test_get_stats(self):
        cache = SemanticCache()
        cache.set("q", [1.0], "a")
        cache.get("q", [1.0])  # 1 hit
        cache.get("nope", [-1.0])  # 与已有条目方向相反 → miss
        stats = cache.get_stats()
        assert stats["size"] == 1
        assert stats["hit_rate"] == 0.5


class TestCosine:
    def test_identical(self):
        cache = SemanticCache()
        assert cache._cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)

    def test_orthogonal_zero(self):
        cache = SemanticCache()
        assert cache._cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0

    def test_zero_norm_returns_zero(self):
        cache = SemanticCache()
        assert cache._cosine_similarity([], []) == 0.0
        assert cache._cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0

    def test_magnitude_normalized(self):
        cache = SemanticCache()
        # 数值放大不影响余弦值（与方向相关）。
        assert cache._cosine_similarity([2.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)


def test_cache_warmer_warmup():
    cache = SemanticCache()
    warmer = CacheWarmer(cache)
    count = warmer.warmup(
        [
            {"query": "a", "embedding": [1.0], "answer": "1"},
            {"query": "b", "embedding": [1.0], "answer": "2", "metadata": {"k": "v"}},
        ]
    )
    assert count == 2
    assert cache.get("a", [1.0]) == ("1", {})
