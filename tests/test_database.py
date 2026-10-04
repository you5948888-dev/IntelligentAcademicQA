"""core/database.py 数据库工厂（初始化、建表、会话、作用域事务、关闭）确定性单测。"""

import pytest
from sqlalchemy import inspect, text
from sqlalchemy.orm import Session

from app.core.database import DatabaseFactory, get_db_session, init_database


@pytest.fixture
def reset_factory(monkeypatch):
    """重置工厂类级状态，隔离各测试。"""
    monkeypatch.setattr(DatabaseFactory, "_engine", None)
    monkeypatch.setattr(DatabaseFactory, "_session_factory", None)
    monkeypatch.setattr(DatabaseFactory, "_initialized", False)
    yield
    monkeypatch.setattr(DatabaseFactory, "_engine", None)
    monkeypatch.setattr(DatabaseFactory, "_session_factory", None)
    monkeypatch.setattr(DatabaseFactory, "_initialized", False)


def _sqlite_url(tmp_path):
    return f"sqlite:///{tmp_path}/test.db"


class TestInit:
    def test_initialize_sets_engine(self, tmp_path, reset_factory):
        url = _sqlite_url(tmp_path)
        DatabaseFactory.initialize(url)
        assert DatabaseFactory._initialized is True
        engine = DatabaseFactory.get_engine()
        assert str(engine.url).startswith("sqlite")

    def test_initialize_idempotent(self, tmp_path, reset_factory):
        url = _sqlite_url(tmp_path)
        DatabaseFactory.initialize(url)
        # 再次初始化不应覆盖已有配置
        DatabaseFactory.initialize("sqlite:///should_not_apply.db")
        assert DatabaseFactory._engine is not None
        assert str(DatabaseFactory._engine.url).startswith("sqlite")

    def test_initialize_uninitialized_raises(self, reset_factory):
        with pytest.raises(RuntimeError):
            DatabaseFactory.get_session()

    def test_initialize_with_config_default(self, tmp_path, reset_factory):
        # 不传 url 时走 get_config 默认值构造引擎
        DatabaseFactory.initialize()
        assert DatabaseFactory._initialized is True
        assert DatabaseFactory._engine is not None


class TestSchema:
    def test_create_tables_before_init_raises(self, reset_factory):
        with pytest.raises(RuntimeError):
            DatabaseFactory.create_tables()

    def test_create_tables_ok(self, tmp_path, reset_factory):
        DatabaseFactory.initialize(_sqlite_url(tmp_path))
        DatabaseFactory.create_tables()  # 不抛异常即为成功
        # 模型模块是惰性导入的，create_tables 必须自行确保模型已注册，
        # 否则会静默建 0 张表（历史缺陷）：这里直接校验物理表是否落地。
        tables = set(inspect(DatabaseFactory.get_engine()).get_table_names())
        assert {"users", "conversations", "messages", "documents", "feedbacks"} <= tables


class TestSession:
    def test_get_session_returns_session(self, tmp_path, reset_factory):
        DatabaseFactory.initialize(_sqlite_url(tmp_path))
        s = DatabaseFactory.get_session()
        assert isinstance(s, Session)
        result = s.execute(text("SELECT 1")).scalar()
        assert result == 1
        s.close()

    def test_session_scope_commits(self, tmp_path, reset_factory):
        DatabaseFactory.initialize(_sqlite_url(tmp_path))
        DatabaseFactory.create_tables()
        # 建一张临时表验证提交语义
        with DatabaseFactory.session_scope() as s:
            s.execute(text("CREATE TABLE IF NOT EXISTS t (id INTEGER PRIMARY KEY, v TEXT)"))
            s.execute(text("INSERT INTO t (v) VALUES (:v)"), {"v": "hello"})
        with DatabaseFactory.session_scope() as s:
            row = s.execute(text("SELECT v FROM t")).scalar()
            assert row == "hello"

    def test_session_scope_rollback_on_error(self, tmp_path, reset_factory):
        DatabaseFactory.initialize(_sqlite_url(tmp_path))
        DatabaseFactory.create_tables()
        with pytest.raises(RuntimeError):
            with DatabaseFactory.session_scope() as s:
                s.execute(text("CREATE TABLE IF NOT EXISTS rb (id INTEGER PRIMARY KEY, v TEXT)"))
                s.execute(text("INSERT INTO rb (v) VALUES (:v)"), {"v": "x"})
                raise RuntimeError("boom")
        # 回滚后事务内插入不应持久化（表存在但无数据）
        with DatabaseFactory.session_scope() as s:
            cnt = s.execute(text("SELECT COUNT(*) FROM rb")).scalar()
        assert cnt == 0

    def test_close_disposes_and_reset(self, tmp_path, reset_factory):
        DatabaseFactory.initialize(_sqlite_url(tmp_path))
        DatabaseFactory.close()
        assert DatabaseFactory._engine is None
        assert DatabaseFactory._session_factory is None
        assert DatabaseFactory._initialized is False

    def test_close_then_reinit(self, tmp_path, reset_factory):
        DatabaseFactory.initialize(_sqlite_url(tmp_path))
        DatabaseFactory.close()
        DatabaseFactory.initialize(_sqlite_url(tmp_path))
        assert DatabaseFactory._initialized is True


class TestHelpers:
    def test_get_db_session(self, tmp_path, reset_factory):
        DatabaseFactory.initialize(_sqlite_url(tmp_path))
        s = get_db_session()
        assert isinstance(s, Session)
        s.close()

    def test_init_database(self, tmp_path, reset_factory):
        init_database(_sqlite_url(tmp_path))
        assert DatabaseFactory._initialized is True
