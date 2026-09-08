"""core/cache_advanced.py 高级缓存（LRU/分层/键生成/装饰器）确定性单测。"""

import json

import app.core.cache_advanced as ca
from app.core.cache_advanced import (
    LRUCache,
    TieredCache,
    cache_key,
    cached,
    get_tiered_cache,
)


class FakeL2:
    """轻量内存假 Redis，用于确定性测试 L2 读写路径。"""

    def __init__(self):
        self.store = {}

    def get(self, key):
        return self.store.get(key)

    def setex(self, key, ttl, value):
        self.store[key] = value

    def delete(self, key):
        self.store.pop(key, None)

    def flushdb(self):
        self.store.clear()

    def dbsize(self):
        return len(self.store)

    def info(self):
        return {"used_memory_human": "1K"}


class TestLRUCache:
    def test_get_set_and_mru(self):
        c = LRUCache(capacity=2)
        c.put("a", 1)
        c.put("b", 2)
        assert c.get("a") == 1  # 触碰 a → b 变最旧
        c.put("c", 3)  # 淘汰最旧 b
        assert c.get("b") is None
        assert c.get("c") == 3

    def test_hits_misses_and_rate(self):
        c = LRUCache()
        c.get("x")
        c.put("k", 1)
        c.get("k")
        assert c.hits == 1 and c.misses == 1
        assert c.hit_rate == 0.5

    def test_hit_rate_empty(self):
        assert LRUCache().hit_rate == 0

    def test_put_existing_moves_to_end(self):
        c = LRUCache(capacity=2)
        c.put("a", 1)
        c.put("b", 2)
        c.put("a", 10)  # a 变最新
        c.put("c", 3)  # 淘汰 b
        assert c.get("a") == 10 and c.get("b") is None

    def test_delete_and_clear(self):
        c = LRUCache()
        c.put("a", 1)
        assert c.delete("a") is True
        assert c.delete("a") is False
        c.put("b", 2)
        c.clear()
        assert c.hits == 0 and c.misses == 0 and c.get("b") is None

    def test_get_stats(self):
        stats = LRUCache(capacity=5).get_stats()
        assert stats["size"] == 0 and stats["capacity"] == 5
        assert stats["hit_rate"] == 0


class TestTieredCache:
    def test_l1_only(self):
        t = TieredCache()
        t.put("k", {"v": 1})
        assert t.l2 is None
        assert t.get("k") == {"v": 1}
        assert t.get_stats()["l2_enabled"] is False

    def test_l2_write_serializes(self):
        t = TieredCache()
        t.l2 = FakeL2()
        t.put("k", {"a": 1}, ttl=60)
        assert t.l2.store["k"] == json.dumps({"a": 1}, ensure_ascii=False)
        assert t.get("k") == {"a": 1}  # L1 命中

    def test_l2_read_backfills_l1(self):
        t = TieredCache()
        t.l2 = FakeL2()
        t.put("k", {"a": 1})
        t.l1.delete("k")  # 清掉 L1，强制走 L2
        value = t.get("k")
        assert value == {"a": 1}  # 反序列化返回
        assert t.l1.get("k") == {"a": 1}  # 已回填 L1

    def test_miss_returns_none(self):
        t = TieredCache()
        t.l2 = FakeL2()
        assert t.get("missing") is None

    def test_delete_both_layers(self):
        t = TieredCache()
        t.l2 = FakeL2()
        t.put("k", 1)
        t.delete("k")
        assert t.get("k") is None and not t.l2.store

    def test_clear_both_layers(self):
        t = TieredCache()
        t.l2 = FakeL2()
        t.put("a", 1)
        t.clear()
        assert not t.l1.cache and not t.l2.store

    def test_stats_with_l2(self):
        t = TieredCache()
        t.l2 = FakeL2()
        t.put("k", 1)
        stats = t.get_stats()
        assert stats["l2_enabled"] is True
        assert stats["l2"]["keys"] == 1
        assert stats["l2"]["memory_used"] == "1K"


class TestCacheKey:
    def test_deterministic_and_sorted_kwargs(self):
        a = cache_key("x", b=1, a=2)
        b = cache_key("x", a=2, b=1)  # kwargs 顺序无关
        assert a == b
        assert len(a) == 32  # md5 hex

    def test_ignores_content(self):
        assert cache_key(1, "a") == cache_key(1, "a")


class TestCachedDecorator:
    def test_hit_and_miss(self):
        cache = TieredCache()
        calls = []

        @cached(cache, ttl=60, key_prefix="demo")
        def compute(x):
            calls.append(x)
            return x * 2

        assert compute(4) == 8
        assert compute(4) == 8
        assert calls == [4]  # 第二次命中缓存

    def test_different_args_isolate(self):
        cache = TieredCache()
        calls = []

        @cached(cache)
        def compute(x):
            calls.append(x)
            return x

        compute(1)
        compute(2)
        assert calls == [1, 2]


class TestGetTieredCache:
    def test_singleton(self, monkeypatch):
        ca._cache = None
        c1 = get_tiered_cache()
        assert get_tiered_cache() is c1
        ca._cache = None

    def test_returns_tiered_cache(self, monkeypatch):
        ca._cache = None
        assert isinstance(get_tiered_cache(), TieredCache)
        ca._cache = None
