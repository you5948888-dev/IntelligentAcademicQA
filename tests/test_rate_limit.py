"""限流中间件（RateLimitStore 冻结时间 + 中间件集成）的确定性单测。"""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.middleware.rate_limit import RateLimitStore, register_rate_limit


class TestRateLimitStore:
    def test_allowed_within_limit(self, monkeypatch):
        timeline = [100.0]
        monkeypatch.setattr("app.middleware.rate_limit.time.time", lambda: timeline[0])
        store = RateLimitStore()
        ok, info = store.is_allowed("ip:1", max_requests=3, window_seconds=60)
        assert ok is True
        assert info["limit"] == 3
        assert info["remaining"] == 2  # 3 - 0(当前) - 1

    def test_allowed_tracks_remaining(self, monkeypatch):
        timeline = [100.0]
        monkeypatch.setattr("app.middleware.rate_limit.time.time", lambda: timeline[0])
        store = RateLimitStore()
        store.is_allowed("ip:1", 3, 60)
        _, info = store.is_allowed("ip:1", 3, 60)
        assert info["remaining"] == 1

    def test_blocked_at_limit(self, monkeypatch):
        timeline = [100.0]
        monkeypatch.setattr("app.middleware.rate_limit.time.time", lambda: timeline[0])
        store = RateLimitStore()
        for _ in range(3):
            store.is_allowed("ip:1", 3, 60)
        ok, info = store.is_allowed("ip:1", 3, 60)
        assert ok is False
        assert info["remaining"] == 0
        assert info["reset"] > 0

    def test_blocked_then_reset_after_window(self, monkeypatch):
        timeline = [100.0]
        monkeypatch.setattr("app.middleware.rate_limit.time.time", lambda: timeline[0])
        store = RateLimitStore()
        for _ in range(3):
            store.is_allowed("ip:1", 3, 60)
        # 窗口推进到所有记录过期
        timeline[0] = 200.0
        ok, _ = store.is_allowed("ip:1", 3, 60)
        assert ok is True

    def test_keys_isolated(self, monkeypatch):
        timeline = [100.0]
        monkeypatch.setattr("app.middleware.rate_limit.time.time", lambda: timeline[0])
        store = RateLimitStore()
        store.is_allowed("ip:a", 1, 60)
        assert store.is_allowed("ip:b", 1, 60)[0] is True  # 不同键不受影响

    def test_cleanup_removes_stale_keys(self, monkeypatch):
        timeline = [100.0]
        monkeypatch.setattr("app.middleware.rate_limit.time.time", lambda: timeline[0])
        store = RateLimitStore()
        store.is_allowed("ip:1", 3, 60)
        timeline[0] = 100.0 + 7200  # 超过 max_age=3600
        store.cleanup(max_age=3600)
        assert "ip:1" not in store._requests


def _make_client(config) -> TestClient:
    app = FastAPI()

    @app.get("/ok")
    def ok():
        return {"ok": True}

    @app.get("/other")
    def other():
        return {"ok": True}

    register_rate_limit(app, config=config)
    return TestClient(app, raise_server_exceptions=False)


class TestRateLimitMiddleware:
    def test_allowed_requests_and_headers(self):
        client = _make_client(
            {"enabled": True, "default_limit": 5, "default_window": 60, "path_limits": {}}
        )
        resp = client.get("/ok")
        assert resp.status_code == 200
        assert resp.headers["X-RateLimit-Limit"] == "5"

    def test_exceeding_limit_returns_429(self):
        client = _make_client(
            {"enabled": True, "default_limit": 2, "default_window": 60, "path_limits": {}}
        )
        assert client.get("/ok").status_code == 200
        assert client.get("/ok").status_code == 200
        blocking = client.get("/ok")
        assert blocking.status_code == 429
        assert blocking.headers["X-RateLimit-Limit"] == "2"
        assert blocking.headers.get("Retry-After")

    def test_paths_have_isolated_quotas(self):
        """同一来源访问不同路径时，各自独立计数，避免页面请求挤占问答配额。"""
        client = _make_client(
            {"enabled": True, "default_limit": 1, "default_window": 60, "path_limits": {}}
        )
        assert client.get("/ok").status_code == 200
        assert client.get("/ok").status_code == 429
        assert client.get("/other").status_code == 200

    def test_disabled_passes_through(self):
        client = _make_client({"enabled": False, "default_limit": 0, "path_limits": {}})
        for _ in range(5):
            assert client.get("/ok").status_code == 200
