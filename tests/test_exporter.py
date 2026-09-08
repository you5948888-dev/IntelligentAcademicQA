"""数据导出器的降级回退单测。

正常情况下导出依赖数据库连接；此处仅验证数据库异常时各导出方法能优雅
返回空结构（[] / 空串 / {}），而不是把异常抛给调用方。
"""

import json

import pytest

import app.utils.exporter as exporter_mod
from app.utils.exporter import DataExporter, export_conversations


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
