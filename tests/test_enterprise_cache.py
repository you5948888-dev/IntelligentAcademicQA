"""企业级缓存模块测试：MemoryCache 内存实现、RedisManager(memory 后端) 与 cached 装饰器。

不依赖真实 Redis；时间通过替换 stdlib time 冻结推进，完全确定性。
"""

import time as time_mod

import pytest

from app.enterprise.cache import MemoryCache, RedisManager, cached


@pytest.fixture
def frozen_time(monkeypatch):
    holder = {"now": 1000.0}
    monkeypatch.setattr(time_mod, "time", lambda: holder["now"])
    holder["advance"] = lambda s: holder.__setitem__("now", holder["now"] + s)
    return holder


@pytest.fixture
def fresh_manager(monkeypatch):
    """绕过单例 __new__，构造一个隔离的 RedisManager + MemoryCache 后端。"""
    import app.enterprise.cache as cache_mod

    manager = RedisManager.__new__(RedisManager)
    cache_mod.RedisManager.__init__(manager)
    manager.client = MemoryCache()
    monkeypatch.setattr(cache_mod, "redis_manager", manager)
    return manager


class TestMemoryCache:
    def test_set_get(self):
        m = MemoryCache()
        m.set("k", "v")
        assert m.get("k") == "v"
        assert m.exists("k") is True

    def test_expiry(self, frozen_time):
        m = MemoryCache()
        m.set("k", "v", ex=10)
        frozen_time["advance"](11)
        assert m.get("k") is None

    def test_delete(self):
        m = MemoryCache()
        m.set("k", "v")
        assert m.delete("k") == 1
        assert m.get("k") is None
        assert m.delete("k") == 0

    def test_incr(self):
        m = MemoryCache()
        assert m.incr("c", 5) == 5
        assert m.incr("c", 2) == 7

    def test_expire_method(self, frozen_time):
        m = MemoryCache()
        m.set("k", "v")
        assert m.expire("k", 5) is True
        frozen_time["advance"](6)
        assert m.get("k") is None
        assert m.expire("missing", 5) is False

    def test_max_size_evicts_oldest(self):
        m = MemoryCache(max_size=2)
        m.set("a", "1")
        m.set("b", "2")
        m.set("c", "3")
        assert m.get("a") is None
        assert m.get("c") == "3"

    def test_ping_and_close(self):
        m = MemoryCache()
        assert m.ping() is True
        m.set("k", "v")
        m.close()
        assert m.get("k") is None


class TestRedisManagerWithMemory:
    def test_set_get_roundtrip(self, frozen_time, fresh_manager):
        m = fresh_manager
        assert m.set("k", {"a": 1}, ttl=300) is True
        assert m.get("k") == {"a": 1}
        assert m.stats["hits"] == 1
        assert m.stats["sets"] == 1

    def test_get_missing_is_miss(self, fresh_manager):
        assert fresh_manager.get("nope") is None
        assert fresh_manager.stats["misses"] == 1

    def test_delete_and_exists(self, fresh_manager):
        m = fresh_manager
        m.set("k", 1)
        assert m.exists("k") is True
        assert m.delete("k") is True
        assert m.exists("k") is False

    def test_incr_via_memory(self, fresh_manager):
        assert fresh_manager.incr("cnt", 3) == 3

    def test_health_check_healthy(self, frozen_time, fresh_manager):
        health = fresh_manager.health_check()
        assert health["status"] == "healthy"

    def test_get_stats_hit_rate(self, frozen_time, fresh_manager):
        m = fresh_manager
        m.get("a")  # miss
        m.set("b", 1)  # not hit/miss
        m.get("b")  # hit
        assert m.get_stats()["hit_rate"] == 0.5


class TestCachedDecorator:
    def test_caches_result(self, fresh_manager):
        calls = []

        @cached(key_prefix="p", ttl=60)
        def compute(x):
            calls.append(x)
            return x * 2

        assert compute(3) == 6
        assert compute(3) == 6  # 命中缓存，不重复调用
        assert calls == [3]

    def test_different_args_different_keys(self, fresh_manager):
        @cached(key_prefix="p")
        def compute(x):
            return x + 1

        assert compute(1) == 2
        assert compute(2) == 3
