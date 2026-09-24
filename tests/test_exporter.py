"""数据导出器的降级回退与成功路径单测。

- 正常路径：用真实 sqlite 内存库 + 真实 ORM 模型，验证 JSON/CSV/统计导出内容。
- 降级路径：数据库异常时各导出方法优雅返回空结构。
"""

import csv
import io
import json

import pytest

import app.utils.exporter as exporter_mod
from app.core.database import DatabaseFactory
from app.models import Conversation, Feedback, Message
from app.utils.exporter import (
    DataExporter,
    export_conversations,
    export_feedbacks,
    export_statistics,
)


@pytest.fixture
def failing_session(monkeypatch):
    """让 DatabaseFactory.session_scope 上下文直接抛异常。"""

    def boom(*args, **kwargs):
        raise RuntimeError("db down")

    monkeypatch.setattr(exporter_mod.DatabaseFactory, "session_scope", boom)


def test_export_conversations_json_falls_back_to_empty(failing_session):
    assert DataExporter().export_conversations_json() == "[]"


def test_export_conversations_csv_falls_back_to_empty(failing_session):
    assert DataExporter().export_conversations_csv() == ""


def test_export_feedbacks_csv_falls_back_to_empty(failing_session):
    assert DataExporter().export_feedbacks_csv() == ""


def test_export_statistics_json_falls_back_to_empty(failing_session):
    assert DataExporter().export_statistics_json() == "{}"


def test_export_conversations_routing(failing_session):
    # format 路由：csv → export_conversations_csv（空串）；json/其他 → 空列表 JSON。
    assert export_conversations(user_id=1, format="csv") == ""
    assert export_conversations(user_id=1, format="json") == "[]"
    assert export_conversations(user_id=1, format="other") == "[]"


def test_export_statistics_is_valid_json_empty(failing_session):
    assert json.loads(DataExporter().export_statistics_json()) == {}


# ---------------- 成功路径（真实 sqlite 内存库 + 真实 ORM） ----------------


@pytest.fixture
def seeded_db(monkeypatch):
    """用 sqlite 内存库初始化 DatabaseFactory 并写入样例数据。"""
    # 保存原类级状态以便测试后恢复
    saved = (
        DatabaseFactory._engine,
        DatabaseFactory._session_factory,
        DatabaseFactory._initialized,
    )
    monkeypatch.setattr(exporter_mod.DatabaseFactory, "_engine", None)
    monkeypatch.setattr(exporter_mod.DatabaseFactory, "_session_factory", None)
    monkeypatch.setattr(exporter_mod.DatabaseFactory, "_initialized", False)
    DatabaseFactory.initialize("sqlite:///:memory:")
    DatabaseFactory.create_tables()

    conv = Conversation(title="测试对话")
    msg1 = Message(conversation_id=1, role="user", content="你好")
    msg2 = Message(conversation_id=1, role="assistant", content="世界")
    fb = Feedback(message_id=1, user_id=1, rating=5, comment="很好", feedback_type="rating")
    with DatabaseFactory.session_scope() as s:
        s.add_all([conv, msg1, msg2, fb])
        s.commit()

    yield DatabaseFactory

    DatabaseFactory.close()
    monkeypatch.setattr(DatabaseFactory, "_engine", saved[0])
    monkeypatch.setattr(DatabaseFactory, "_session_factory", saved[1])
    monkeypatch.setattr(DatabaseFactory, "_initialized", saved[2])


class TestExporterSuccess:
    def test_export_json_contains_conversation(self, seeded_db):
        data = json.loads(DataExporter().export_conversations_json())
        assert len(data) == 1
        assert data[0]["title"] == "测试对话"
        assert data[0]["messages"][0]["content"] == "你好"
        assert data[0]["messages"][1]["role"] == "assistant"

    def test_export_json_excludes_messages_when_disabled(self, seeded_db):
        data = json.loads(DataExporter().export_conversations_json(include_messages=False))
        assert data[0]["title"] == "测试对话"
        assert "messages" not in data[0]

    def test_export_json_filter_by_user_id(self, seeded_db):
        # user_id=999 无匹配 → 空列表
        data = json.loads(DataExporter().export_conversations_json(user_id=999))
        assert data == []

    def test_export_csv_has_header_and_rows(self, seeded_db):
        text = DataExporter().export_conversations_csv()
        rows = text.strip().splitlines()
        assert "ID" in rows[0]
        assert len(rows) == 2  # 表头 + 一行数据

    def test_export_feedbacks_csv(self, seeded_db):
        text = DataExporter().export_feedbacks_csv()
        reader = csv.reader(io.StringIO(text))
        header = next(reader)
        assert "评分" in header
        row = list(reader)[0]
        assert row[3] == "5"  # rating

    def test_export_statistics_json(self, seeded_db):
        stats = json.loads(DataExporter().export_statistics_json())
        assert stats["conversations"]["total"] == 1
        assert stats["messages"]["total"] == 2
        assert stats["messages"]["user"] == 1
        assert stats["messages"]["ai"] == 1
        assert stats["feedbacks"]["total"] == 1
        assert stats["feedbacks"]["avg_rating"] == 5.0

    def test_export_conversations_json_helper(self, seeded_db):
        # 便捷函数路由到 json 导出
        data = json.loads(export_conversations())
        assert len(data) >= 1

    def test_export_feedbacks_helper(self, seeded_db):
        assert csv.reader(io.StringIO(export_feedbacks()))  # 不抛异常即可

    def test_export_statistics_helper(self, seeded_db):
        stats = json.loads(export_statistics())
        assert stats["conversations"]["total"] == 1
