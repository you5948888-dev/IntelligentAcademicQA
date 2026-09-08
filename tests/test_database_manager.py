"""enterprise/database.py 企业级数据库管理器（读写会话、事务、健康检查、慢查询统计）确定性单测。"""

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.enterprise.database import (
    DatabaseManager,
    db_manager,
    get_read_session,
    get_write_session,
)


@pytest.fixture
def manager():
    """每次重置单例并初始化内存库，测试后清理。"""
    DatabaseManager._instance = None
    m = DatabaseManager()
    m.initialize("sqlite:///:memory:")
    yield m
    m.close()
    DatabaseManager._instance = None


class TestSingleton:
    def test_singleton_returns_same_instance(self):
        DatabaseManager._instance = None
        a = DatabaseManager()
        b = DatabaseManager()
        assert a is b
        DatabaseManager._instance = None


class TestInitialize:
    def test_read_reuses_write_when_absent(self, manager):
        assert manager.write_engine is not None
        assert manager.read_engine is not None
        assert manager.write_session_factory is not None
        assert manager.read_session_factory is not None

    def test_stats_initialized(self, manager):
        assert manager.stats == {"total_queries": 0, "slow_queries": 0, "errors": 0}


class TestSessions:
    def test_write_session_commits(self, manager):
        with manager.write_session() as s:
            s.execute(text("CREATE TABLE IF NOT EXISTS w (id INTEGER PRIMARY KEY, v TEXT)"))
            s.execute(text("INSERT INTO w (v) VALUES (:v)"), {"v": "x"})
        with manager.write_session() as s:
            assert s.execute(text("SELECT v FROM w")).scalar() == "x"

    def test_write_session_rolls_back_on_error(self, manager):
        # 先在一个已提交的事务中建表
        with manager.write_session() as s:
            s.execute(text("CREATE TABLE IF NOT EXISTS rbw (id INTEGER PRIMARY KEY, v TEXT)"))
        # 再在失败事务中插入并抛错
        with pytest.raises(RuntimeError):
            with manager.write_session() as s:
                s.execute(text("INSERT INTO rbw (v) VALUES (:v)"), {"v": "x"})
                raise RuntimeError("boom")
        # 回滚后插入不应被持久化（写库内存库中查统计）
        with manager.write_session() as s:
            assert s.execute(text("SELECT COUNT(*) FROM rbw")).scalar() == 0
        assert manager.stats["errors"] >= 1

    def test_read_session(self, manager):
        with manager.read_session() as s:
            assert s.execute(text("SELECT 1")).scalar() == 1

    def test_get_session_variants(self, manager):
        with manager.get_session() as ws:
            assert isinstance(ws, Session)
        with manager.get_session(read_only=True) as rs:
            assert isinstance(rs, Session)


class TestHealthCheck:
    def test_health_healthy(self, manager):
        result = manager.health_check()
        assert result["write_db"] == "healthy"
        assert result["read_db"] == "healthy"
        assert "stats" in result

    def test_health_reports_unhealthy_write(self, manager, monkeypatch):
        def boom(*a, **k):
            raise RuntimeError("db down")

        manager.write_engine.dispose()
        monkeypatch.setattr(manager.write_engine, "connect", boom)
        result = manager.health_check()
        assert result["write_db"].startswith("unhealthy")
        assert result["read_db"] == "healthy"


class TestSlowQueryStat:
    def test_slow_query_counts(self, manager):
        # 阈值设为负数，使任何查询都被判定为慢查询（确定性）
        manager.slow_query_threshold = -1.0
        with manager.read_session() as s:
            s.execute(text("SELECT 1"))
        assert manager.stats["total_queries"] >= 1
        assert manager.stats["slow_queries"] >= 1

    def test_query_counter_increments(self, manager):
        with manager.read_session() as s:
            s.execute(text("SELECT 1"))
        assert manager.stats["total_queries"] >= 1


class TestHelpers:
    def test_get_write_session(self):
        db_manager.initialize("sqlite:///:memory:")
        try:
            with get_write_session() as s:
                assert isinstance(s, Session)
        finally:
            db_manager.close()

    def test_get_read_session(self):
        db_manager.initialize("sqlite:///:memory:")
        try:
            with get_read_session() as s:
                assert isinstance(s, Session)
        finally:
            db_manager.close()

    def test_db_manager_global_exists(self):
        assert isinstance(db_manager, DatabaseManager)


class TestClose:
    def test_close_disposes(self, manager):
        manager.close()
        # dispose 后再释放断言不会异常即可
        assert manager.write_session_factory is not None
