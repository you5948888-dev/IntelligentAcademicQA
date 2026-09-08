"""监控 API（health/metrics/info）的确定性单测。

health_check 直接 asyncio 调用，DB/缓存用假实现注入；/-info 走无外设分支。
"""

import asyncio
import json
from contextlib import contextmanager

from app.api.monitor_api import health_check, liveness_check, metrics, readiness_check, system_info
from app.core import cache as cache_mod
from app.core import database as database_mod


class OkSession:
    def execute(self, *args, **kwargs):
        return None


class FailSession:
    def execute(self, *args, **kwargs):
        raise RuntimeError("db down")


class OkCache:
    def set(self, key, value, ttl=None):
        pass

    def get(self, key):
        return "ok"

    def get_stats(self):
        return {"size": 0}


def _patch_db(monkeypatch, session):
    @contextmanager
    def scope():
        yield session

    monkeypatch.setattr(database_mod.DatabaseFactory, "session_scope", scope)


def _patch_cache(monkeypatch, cache):
    monkeypatch.setattr(cache_mod.CacheFactory, "get_cache", lambda: cache)


def test_health_healthy(monkeypatch):
    _patch_db(monkeypatch, OkSession())
    _patch_cache(monkeypatch, OkCache())
    result = asyncio.run(health_check())
    assert result["status"] == "healthy"
    assert result["checks"]["database"] == "healthy"
    assert result["checks"]["cache"] == "healthy"
    assert "uptime" in result


def test_health_db_failure(monkeypatch):
    _patch_db(monkeypatch, FailSession())
    _patch_cache(monkeypatch, OkCache())
    result = asyncio.run(health_check())
    assert result["status"] == "unhealthy"
    assert result["checks"]["database"].startswith("unhealthy")


def test_health_cache_read_failure(monkeypatch):
    _patch_db(monkeypatch, OkSession())

    class ReadFailCache(OkCache):
        def get(self, key):
            return None  # 读写不一致 → 判为不健康

    _patch_cache(monkeypatch, ReadFailCache())
    result = asyncio.run(health_check())
    assert result["status"] == "unhealthy"
    assert result["checks"]["cache"].startswith("unhealthy")


def test_health_db_probe_uses_text_accepting_execute(monkeypatch):
    """回归：SQLAlchemy 2.0 需要 text() 包裹裸 SQL；execute 必须能接受 text 对象。"""
    captured = []

    class RecordingSession:
        def execute(self, arg, **kw):
            captured.append(arg)

    _patch_db(monkeypatch, RecordingSession())
    _patch_cache(monkeypatch, OkCache())
    asyncio.run(health_check())
    assert captured  # 探针已执行，且未抛“裸字符串需 text()”的 ArgumentError


def test_metrics_structure(monkeypatch):
    _patch_cache(monkeypatch, OkCache())
    result = asyncio.run(metrics())
    assert "system" in result
    assert "cpu_percent" in result["system"]
    assert "memory" in result["system"]
    assert result["cache"] == {"size": 0}


def test_info_structure():
    result = asyncio.run(system_info())
    assert result["name"] == "智能学业问答系统"
    assert isinstance(result["features"], list)
    assert "RAG问答" in result["features"]


def test_liveness_always_alive():
    result = asyncio.run(liveness_check())
    assert result["status"] == "alive"


def test_readiness_ready_when_healthy(monkeypatch):
    _patch_db(monkeypatch, OkSession())
    _patch_cache(monkeypatch, OkCache())
    resp = asyncio.run(readiness_check())
    assert resp.status_code == 200
    assert json.loads(resp.body)["status"] == "ready"


def test_readiness_not_ready_when_db_down(monkeypatch):
    _patch_db(monkeypatch, FailSession())
    _patch_cache(monkeypatch, OkCache())
    resp = asyncio.run(readiness_check())
    assert resp.status_code == 503
    assert json.loads(resp.body)["status"] == "not_ready"
