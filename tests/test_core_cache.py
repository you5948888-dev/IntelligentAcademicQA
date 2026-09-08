"""core/cache.py 内存缓存 + 工厂 + 装饰器（时间冻结，确定性）。"""

import time as time_mod

import pytest

import app.core.cache as cache_mod
from app.core.cache import CacheFactory, MemoryCache, cached, get_cache


@pytest.fixture
def frozen_time(monkeypatch):
    holder = {"now": 1000.0}
    monkeypatch.setattr(time_mod, "time", lambda: holder["now"])
    holder["advance"] = lambda s: holder.__setitem__("now", holder["now"] + s)
    return holder


class TestMemoryCache:
    def test_set_get(self, frozen_time):
        c = MemoryCache()
        c.set("k", {"a": 1})
        assert c.get("k") == {"a": 1}
        assert c.exists("k") is True

    def test_expiry(self, frozen_time):
        c = MemoryCache()
        c.set("k", "v", ttl=10)
        frozen_time["advance"](11)
        assert c.get("k") is None
        assert c.exists("k") is False

    def test_delete_and_clear(self, frozen_time):
        c = MemoryCache()
        c.set("a", 1)
        c.delete("a")
        assert c.get("a") is None
        c.set("b", 2)
        c.clear()
        assert c.get("b") is None

    def test_missing_returns_none(self, frozen_time):
        assert MemoryCache().get("nope") is None

    def test_evicts_oldest_on_full(self, frozen_time):
        c = MemoryCache(max_size=2)
        c.set("a", 1)
        frozen_time["advance"](1)
        c.set("b", 2)
        frozen_time["advance"](1)
        c.set("c", 3)  # 淘汰最旧的 a
        assert c.get("a") is None
        assert c.get("b") == 2

    def test_get_stats(self, frozen_time):
        stats = MemoryCache(max_size=50).get_stats()
        assert stats["type"] == "memory"
        assert stats["max_size"] == 50

    def test_ttl_zero_no_expiry(self, frozen_time):
        c = MemoryCache()
        c.set("k", "v", ttl=0)
        frozen_time["advance"](100000)
        assert c.get("k") == "v"


class TestCacheFactory:
    def test_default_memory(self, monkeypatch):
        CacheFactory.reset()
        monkeypatch.setattr(cache_mod, "get_config", lambda key, default=None: {})
        cache = CacheFactory._create_cache()
        assert isinstance(cache, MemoryCache)

    def test_redis_failure_falls_back_to_memory(self, monkeypatch):
        CacheFactory.reset()
        monkeypatch.setattr(
            cache_mod, "get_config", lambda key, default=None: {"redis_url": "redis://x/0"}
        )

        class _BadRedis:
            def from_url(self, *a, **k):
                return self

            def ping(self):
                raise ConnectionError("no redis")

        import sys

        monkeypatch.setitem(sys.modules, "redis", _BadRedis())
        cache = CacheFactory._create_cache()
        assert isinstance(cache, MemoryCache)

    def test_reset_and_singleton(self, monkeypatch):
        monkeypatch.setattr(cache_mod, "get_config", lambda key, default=None: {})
        CacheFactory.reset()
        a = CacheFactory.get_cache()
        assert CacheFactory.get_cache() is a
        CacheFactory.reset()
        assert CacheFactory.get_cache() is not a


class TestCachedDecorator:
    def test_caches_result(self, frozen_time, monkeypatch):
        monkeypatch.setattr(cache_mod, "get_config", lambda key, default=None: {})
        CacheFactory.reset()
        calls = []

        @cached(ttl=60, key_prefix="p")
        def compute(x):
            calls.append(x)
            return x * 2

        assert compute(3) == 6
        assert compute(3) == 6
        assert calls == [3]
        CacheFactory.reset()

    def test_get_cache_helper(self, monkeypatch):
        monkeypatch.setattr(cache_mod, "get_config", lambda key, default=None: {})
        CacheFactory.reset()
        assert isinstance(get_cache(), MemoryCache)
        CacheFactory.reset()
