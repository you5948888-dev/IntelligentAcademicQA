"""限流器（滑动窗口 / 令牌桶 / 管理器）的确定性单测（时间冻结/推进）。"""

import pytest

from app.enterprise.rate_limiter import (
    RateLimitConfig,
    RateLimiter,
    RateLimitStrategy,
    SlidingWindowRateLimiter,
    TokenBucketRateLimiter,
)


@pytest.fixture
def frozen_time(monkeypatch):
    import time as time_mod

    holder = {"now": 1000.0}
    monkeypatch.setattr(time_mod, "time", lambda: holder["now"])
    holder["advance"] = lambda s: holder.__setitem__("now", holder["now"] + s)
    return holder


class TestSlidingWindow:
    def test_allows_up_to_max(self, frozen_time):
        limiter = SlidingWindowRateLimiter(max_requests=3, window_seconds=60)
        assert limiter.is_allowed("u") is True
        assert limiter.is_allowed("u") is True
        assert limiter.is_allowed("u") is True
        # 第四个被拒。
        assert limiter.is_allowed("u") is False
        assert limiter.get_remaining("u") == 0

    def test_expired_requests_evicted(self, frozen_time):
        limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=60)
        assert limiter.is_allowed("u") is True  # t=1000
        assert limiter.is_allowed("u") is True  # t=1000
        assert limiter.is_allowed("u") is False

        frozen_time["advance"](61)  # 旧请求滑出窗口
        assert limiter.is_allowed("u") is True

    def test_remaining(self, frozen_time):
        limiter = SlidingWindowRateLimiter(max_requests=3, window_seconds=60)
        assert limiter.get_remaining("k") == 3
        limiter.is_allowed("k")
        assert limiter.get_remaining("k") == 2


class TestTokenBucket:
    def test_burst_then_refill(self, frozen_time):
        # rate = 60/60 = 1 令牌/秒，burst=3。
        limiter = TokenBucketRateLimiter(max_requests=60, window_seconds=60, burst_size=3)
        assert limiter.is_allowed("k") is True
        assert limiter.is_allowed("k") is True
        assert limiter.is_allowed("k") is True
        assert limiter.is_allowed("k") is False  # burst 耗尽

        frozen_time["advance"](10)
        assert limiter.is_allowed("k") is True  # 令牌回填到 burst。

    def test_remaining(self, frozen_time):
        limiter = TokenBucketRateLimiter(max_requests=60, window_seconds=60, burst_size=3)
        assert limiter.get_remaining("missing") == 3  # 未创建键直接给 burst
        limiter.is_allowed("k")
        assert limiter.get_remaining("k") == 2


class TestRateLimiterManager:
    def test_missing_limiter_allows(self, frozen_time):
        rl = RateLimiter()
        assert rl.is_allowed("nope", "k") is True
        assert rl.stats["allowed_requests"] == 1

    def test_token_bucket_creation_and_block(self, frozen_time):
        rl = RateLimiter()
        rl.create_limiter(
            "tb",
            RateLimitConfig(strategy=RateLimitStrategy.TOKEN_BUCKET, burst_size=1),
        )
        assert rl.is_allowed("tb", "k") is True
        assert rl.is_allowed("tb", "k") is False
        assert rl.stats["rejected_requests"] == 1

    def test_sliding_window_creation(self, frozen_time):
        rl = RateLimiter()
        rl.create_limiter(
            "sw",
            RateLimitConfig(strategy=RateLimitStrategy.SLIDING_WINDOW, max_requests=2),
        )
        assert rl.is_allowed("sw", "k") is True
        assert rl.is_allowed("sw", "k") is True
        assert rl.is_allowed("sw", "k") is False

    def test_get_remaining_missing(self, frozen_time):
        assert RateLimiter().get_remaining("missing", "k") == 999999
