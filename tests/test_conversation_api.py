"""app/api/conversation_api.py 对话管理API确定性单测。

ConversationService 全部桩掉：不触达真实数据库。
重点覆盖：正常契约、入参校验、内部异常不外泄、业务异常文案保留。
"""

import logging

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import conversation_api
from app.core import ExceptionFactory
from app.middleware.exception_handler import register_exception_handlers

SECRET = "内部细节 /opt/secret/model"


@pytest.fixture
def app():
    application = FastAPI()
    register_exception_handlers(application)
    application.include_router(conversation_api.router)
    return application


@pytest.fixture
def client(app):
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def calls(monkeypatch):
    """桩掉 ConversationService，记录调用参数。"""
    recorded = []
    results = {
        "create_conversation": {"id": 1, "title": "新对话"},
        "get_conversations": [{"id": 1}],
        "get_conversation": {"id": 1, "messages": []},
        "update_conversation_title": {"id": 1, "title": "改"},
        "delete_conversation": True,
        "add_message": {"id": 9, "role": "user", "content": "你好"},
        "get_messages": [{"id": 9}],
    }

    def recorder(name, result):
        def fake(*args, **kwargs):
            recorded.append({"name": name, "args": args, "kwargs": kwargs})
            return result

        return fake

    for name, result in results.items():
        monkeypatch.setattr(conversation_api.ConversationService, name, recorder(name, result))
    return recorded


class TestCreateConversation:
    def test_success(self, client, calls):
        resp = client.post("/api/conversations", json={"title": "课程咨询", "user_id": 3})

        assert resp.status_code == 200
        assert resp.json() == {"status": "success", "data": {"id": 1, "title": "新对话"}}
        assert calls[0]["kwargs"] == {"user_id": 3, "title": "课程咨询"}

    def test_rejects_overlong_title(self, client, calls):
        resp = client.post("/api/conversations", json={"title": "x" * 201})
        assert resp.status_code == 422
        assert calls == []


class TestListConversations:
    def test_defaults(self, client, calls):
        resp = client.get("/api/conversations")

        assert resp.json()["status"] == "success"
        assert calls[0]["kwargs"] == {"user_id": None, "limit": 50, "offset": 0}

    @pytest.mark.parametrize("limit", [0, 101])
    def test_rejects_out_of_range_limit(self, client, calls, limit):
        resp = client.get("/api/conversations", params={"limit": limit})
        assert resp.status_code == 422
        assert calls == []

    def test_internal_error_is_generic_and_logged(self, client, monkeypatch, caplog):
        def boom(**kwargs):
            raise RuntimeError(SECRET)

        monkeypatch.setattr(conversation_api.ConversationService, "get_conversations", boom)

        with caplog.at_level(logging.ERROR):
            resp = client.get("/api/conversations")

        assert resp.status_code == 500
        assert "secret" not in resp.text
        assert resp.json()["message"] == "系统内部错误"
        assert "获取对话列表失败" in caplog.text


class TestGetConversation:
    def test_success(self, client, calls):
        resp = client.get("/api/conversations/5")

        assert resp.json()["data"] == {"id": 1, "messages": []}
        assert calls[0]["args"] == (5,)

    def test_business_exception_keeps_message(self, client, monkeypatch):
        def boom(conversation_id):
            raise ExceptionFactory.not_found("对话不存在")

        monkeypatch.setattr(conversation_api.ConversationService, "get_conversation", boom)

        resp = client.get("/api/conversations/999")

        assert resp.status_code == 404
        assert resp.json()["message"] == "对话不存在"

    def test_internal_error_is_generic(self, client, monkeypatch):
        def boom(conversation_id):
            raise RuntimeError(SECRET)

        monkeypatch.setattr(conversation_api.ConversationService, "get_conversation", boom)

        resp = client.get("/api/conversations/1")

        assert resp.status_code == 500
        assert "secret" not in resp.text
        assert resp.json()["message"] == "系统内部错误"


class TestUpdateAndDelete:
    def test_update_title_success(self, client, calls):
        resp = client.put("/api/conversations/2/title", json={"title": "新标题"})

        assert resp.json()["data"] == {"id": 1, "title": "改"}
        assert calls[0]["kwargs"] == {"conversation_id": 2, "title": "新标题"}

    def test_update_title_requires_value(self, client, calls):
        resp = client.put("/api/conversations/2/title", json={})
        assert resp.status_code == 422
        assert calls == []

    def test_delete_success(self, client, calls):
        resp = client.delete("/api/conversations/4")

        assert resp.json() == {"status": "success", "message": "对话已删除"}
        assert calls[0]["args"] == (4,)


class TestMessages:
    def test_add_message_success(self, client, calls):
        resp = client.post(
            "/api/conversations/1/messages",
            json={"role": "user", "content": "你好", "metadata": {"k": "v"}},
        )

        assert resp.json()["data"]["id"] == 9
        assert calls[0]["kwargs"] == {
            "conversation_id": 1,
            "role": "user",
            "content": "你好",
            "metadata": {"k": "v"},
        }

    @pytest.mark.parametrize(
        "payload",
        [{"role": "ghost", "content": "hi"}, {"role": "user", "content": ""}],
    )
    def test_add_message_rejects_invalid_payload(self, client, calls, payload):
        resp = client.post("/api/conversations/1/messages", json=payload)
        assert resp.status_code == 422
        assert calls == []

    def test_get_messages_success(self, client, calls):
        resp = client.get("/api/conversations/1/messages", params={"limit": 5, "offset": 2})

        assert resp.json()["data"] == [{"id": 9}]
        assert calls[0]["kwargs"] == {"conversation_id": 1, "limit": 5, "offset": 2}

    @pytest.mark.parametrize("limit", [0, 501])
    def test_get_messages_rejects_out_of_range_limit(self, client, calls, limit):
        resp = client.get("/api/conversations/1/messages", params={"limit": limit})
        assert resp.status_code == 422
        assert calls == []
