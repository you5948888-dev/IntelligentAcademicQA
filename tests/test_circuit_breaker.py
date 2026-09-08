"""熔断器状态机的确定性单测（时间通过 monkeypatch 冻结/推进，不改真实时钟）。"""

import pytest

from app.enterprise.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerConfig,
    CircuitBreakerManager,
    CircuitBreakerOpenError,
    CircuitState,
)


@pytest.fixture
def frozen_time(monkeypatch):
    """让模块内 time.time 返回可手动推进的假时钟（直接替换共享 stdlib time）。"""
    import time as time_mod

    holder = {"now": 1000.0}
    monkeypatch.setattr(time_mod, "time", lambda: holder["now"])
    holder["advance"] = lambda s: holder.__setitem__("now", holder["now"] + s)
    return holder


def _breaker(**kw):
    config = CircuitBreakerConfig(
        failure_threshold=kw.get("failure_threshold", 2),
        success_threshold=kw.get("success_threshold", 2),
        timeout=kw.get("timeout", 5.0),
        half_open_max_calls=kw.get("half_open_max_calls", 2),
    )
    return CircuitBreaker("t", config)


def _ok():
    return "ok"


def _boom():
    raise ValueError("boom")


class TestClosedState:
    def test_success_path(self):
        cb = _breaker()
        assert cb.call(_ok) == "ok"
        assert cb.state == CircuitState.CLOSED
        assert cb.stats["total_calls"] == 1
        assert cb.stats["successful_calls"] == 1

    def test_success_resets_failure_count(self):
        cb = _breaker()
        cb._on_failure()
        assert cb.failure_count == 1
        cb.call(_ok)
        assert cb.failure_count == 0

    def test_opens_after_threshold(self):
        cb = _breaker()
        with pytest.raises(ValueError):
            cb.call(_boom)
        with pytest.raises(ValueError):
            cb.call(_boom)
        assert cb.state == CircuitState.OPEN
        assert cb.stats["state_changes"] == 1


class TestOpenState:
    def test_rejects_when_open(self, frozen_time):
        cb = _breaker()
        for _ in range(2):
            with pytest.raises(ValueError):
                cb.call(_boom)
        assert cb.state == CircuitState.OPEN
        with pytest.raises(CircuitBreakerOpenError):
            cb.call(_ok)
        assert cb.stats["rejected_calls"] == 1

    def test_still_rejects_within_timeout(self, frozen_time):
        cb = _breaker()
        for _ in range(2):
            with pytest.raises(ValueError):
                cb.call(_boom)
        frozen_time["advance"](2)  # < timeout=5
        with pytest.raises(CircuitBreakerOpenError):
            cb.call(_ok)


class TestHalfOpen:
    def test_opens_then_recovers_to_closed(self, frozen_time):
        cb = _breaker()
        for _ in range(2):
            with pytest.raises(ValueError):
                cb.call(_boom)
        assert cb.state == CircuitState.OPEN

        # 超时后放行一个探测调用 → 半开。
        frozen_time["advance"](10)
        assert cb.call(_ok) == "ok"
        assert cb.state == CircuitState.HALF_OPEN

        # 半开下再成功一次即达阈值 → 关闭。
        assert cb.call(_ok) == "ok"
        assert cb.state == CircuitState.CLOSED

    def test_half_open_failure_reopens(self, frozen_time):
        cb = _breaker()
        for _ in range(2):
            with pytest.raises(ValueError):
                cb.call(_boom)
        frozen_time["advance"](10)
        assert cb.call(_ok) == "ok"  # 进入半开

        with pytest.raises(ValueError):
            cb.call(_boom)  # 半开失败 → 重新打开
        assert cb.state == CircuitState.OPEN

    def test_half_open_limits_probes(self, frozen_time):
        # success_threshold 拉高，避免半开下的探测成功提前把状态拉回 closed，
        # 以便单独验证 half-open 并发名额限制。
        cb = _breaker(half_open_max_calls=1, success_threshold=10)
        for _ in range(2):
            with pytest.raises(ValueError):
                cb.call(_boom)
        frozen_time["advance"](10)
        assert cb.state == CircuitState.OPEN
        # 过渡调用把状态拉入半开（不计入 half_open 名额）。
        assert cb.call(_ok) == "ok"
        assert cb.state == CircuitState.HALF_OPEN
        # 半开名额=1：再放行一个，此后被拒。
        assert cb.call(_ok) == "ok"
        with pytest.raises(CircuitBreakerOpenError):
            cb.call(_ok)


def test_reset(frozen_time):
    cb = _breaker()
    for _ in range(2):
        with pytest.raises(ValueError):
            cb.call(_boom)
    assert cb.state == CircuitState.OPEN
    cb.reset()
    assert cb.state == CircuitState.CLOSED
    # reset 直接置位，不增加 state_changes 计数。
    assert cb.stats["state_changes"] == 1
    assert cb.call(_ok) == "ok"


def test_get_stats_shape():
    cb = _breaker()
    cb.call(_ok)
    stats = cb.get_stats()
    assert stats["name"] == "t"
    assert stats["state"] == "closed"
    assert stats["successful_calls"] == 1


def test_manager_singleton_and_get_or_create():
    cb = CircuitBreakerManager()
    cb.breakers.clear()
    b1 = cb.get_or_create("key1")
    assert cb.get_or_create("key1") is b1
    assert "key1" in cb.get_all_stats()
