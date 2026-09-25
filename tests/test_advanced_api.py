"""app/api/advanced_api.py 高级功能API确定性单测。

记忆管理器 / 反思 / 人工干预全部桩掉：不触达真实记忆存储与 LLM。
"""

import logging
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import advanced_api
from app.middleware.exception_handler import register_exception_handlers

SECRET = "内部细节 /opt/secret/model"


@pytest.fixture
def app():
    application = FastAPI()
    register_exception_handlers(application)
    application.include_router(advanced_api.router)
    return application


@pytest.fixture
def client(app):
    return TestClient(app, raise_server_exceptions=False)


class FakeMemoryManager:
    """记忆管理器桩。"""

    def __init__(self):
        self.added = []
        self.max_tokens = None
        self.search_args = None

    def get_context(self, max_tokens):
        self.max_tokens = max_tokens
        return "上下文"

    def get_recent_messages(self, n):
        return [{"role": "user", "content": "hi"}] if n == 10 else []

    def add_message(self, content, role):
        self.added.append((content, role))

    def search_history(self, query, limit):
        self.search_args = (query, limit)
        return [{"content": query}]


@pytest.fixture
def memory(monkeypatch):
    manager = FakeMemoryManager()
    monkeypatch.setattr(advanced_api, "get_memory_manager", lambda *args, **kwargs: manager)
    return manager


class TestMemoryEndpoints:
    def test_get_context(self, client, memory):
        resp = client.get(
            "/api/advanced/memory/context",
            params={"user_id": 1, "conversation_id": 2, "max_tokens": 500},
        )

        assert resp.status_code == 200
        assert resp.json() == {
            "status": "success",
            "data": {"context": "上下文", "recent_messages": [{"role": "user", "content": "hi"}]},
        }
        assert memory.max_tokens == 500

    def test_get_context_internal_error_is_generic_and_logged(self, client, monkeypatch, caplog):
        def boom(user_id=None, conversation_id=None):
            raise RuntimeError(SECRET)

        monkeypatch.setattr(advanced_api, "get_memory_manager", boom)

        with caplog.at_level(logging.ERROR):
            resp = client.get("/api/advanced/memory/context")

        assert resp.status_code == 500
        assert "secret" not in resp.text
        assert resp.json()["message"] == "系统内部错误"
        assert "获取上下文失败" in caplog.text

    def test_add_message(self, client, memory):
        resp = client.post(
            "/api/advanced/memory/message", params={"content": "记住学分", "role": "user"}
        )

        assert resp.json() == {"status": "success"}
        assert memory.added == [("记住学分", "user")]

    def test_add_message_requires_content(self, client, memory):
        resp = client.post("/api/advanced/memory/message")
        assert resp.status_code == 422
        assert memory.added == []

    def test_search_memory(self, client, memory):
        resp = client.get("/api/advanced/memory/search", params={"query": "学分", "limit": 3})

        assert resp.json()["data"] == [{"content": "学分"}]
        assert memory.search_args == ("学分", 3)

    def test_search_memory_requires_query(self, client, memory):
        resp = client.get("/api/advanced/memory/search")
        assert resp.status_code == 422
        assert memory.search_args is None


class TestReflectionEndpoint:
    def test_success(self, client, monkeypatch):
        captured = {}

        def fake_reflect(query, answer, contexts):
            captured.update({"query": query, "answer": answer, "contexts": contexts})
            return SimpleNamespace(to_dict=lambda: {"quality": "good"})

        monkeypatch.setattr(advanced_api, "reflect_answer", fake_reflect)

        resp = client.post(
            "/api/advanced/reflection/evaluate",
            json={"query": "q", "answer": "a", "contexts": ["c1", "c2"]},
        )

        assert resp.json() == {"status": "success", "data": {"quality": "good"}}
        assert captured["contexts"] == ["c1", "c2"]

    def test_context_fallback_to_single_string(self, client, monkeypatch):
        captured = {}

        def fake_reflect(query, answer, contexts):
            captured["contexts"] = contexts
            return SimpleNamespace(to_dict=lambda: {})

        monkeypatch.setattr(advanced_api, "reflect_answer", fake_reflect)

        client.post(
            "/api/advanced/reflection/evaluate",
            json={"query": "q", "answer": "a", "context": "single"},
        )

        assert captured["contexts"] == ["single"]

    def test_requires_answer(self, client, monkeypatch):
        called = []
        monkeypatch.setattr(
            advanced_api, "reflect_answer", lambda **kwargs: called.append(kwargs) or None
        )

        resp = client.post("/api/advanced/reflection/evaluate", json={"query": "q"})

        assert resp.status_code == 422
        assert called == []

    def test_internal_error_is_generic(self, client, monkeypatch):
        def boom(**kwargs):
            raise RuntimeError(SECRET)

        monkeypatch.setattr(advanced_api, "reflect_answer", boom)

        resp = client.post("/api/advanced/reflection/evaluate", json={"query": "q", "answer": "a"})

        assert resp.status_code == 500
        assert "secret" not in resp.text
        assert resp.json()["message"] == "系统内部错误"


class FakeHITL:
    """人工干预管理器桩。"""

    def __init__(self):
        self.review_limit = None

    def get_pending_reviews(self, limit):
        self.review_limit = limit
        return [SimpleNamespace(to_dict=lambda: {"request_id": "r1"})]

    def approve(self, request_id, reviewer, comment):
        return request_id == "r1"

    def reject(self, request_id, reviewer, comment):
        return request_id == "r1"

    def modify(self, request_id, reviewer, modified_answer, comment):
        return request_id == "r1"

    def get_statistics(self):
        return {"pending": 1}


@pytest.fixture
def hitl(monkeypatch):
    manager = FakeHITL()
    monkeypatch.setattr(advanced_api, "get_human_in_loop", lambda: manager)
    return manager


class TestReviewEndpoints:
    def test_pending_list(self, client, hitl):
        resp = client.get("/api/advanced/review/pending", params={"limit": 7})

        assert resp.json() == {"status": "success", "data": [{"request_id": "r1"}]}
        assert hitl.review_limit == 7

    def test_approve_success(self, client, hitl):
        resp = client.post(
            "/api/advanced/review/r1/approve",
            json={"reviewer": "张三", "comment": "通过"},
        )
        assert resp.json() == {"status": "success"}

    def test_approve_missing_review_keeps_business_message(self, client, hitl):
        resp = client.post("/api/advanced/review/ghost/approve", json={"reviewer": "张三"})

        assert resp.status_code == 404
        assert resp.json()["detail"] == "审核请求不存在"

    def test_reject_missing_review_keeps_business_message(self, client, hitl):
        resp = client.post("/api/advanced/review/ghost/reject", json={"reviewer": "张三"})
        assert resp.status_code == 404
        assert resp.json()["detail"] == "审核请求不存在"

    def test_modify_requires_modified_answer(self, client, hitl):
        resp = client.post("/api/advanced/review/r1/modify", json={"reviewer": "张三"})

        assert resp.status_code == 400
        assert resp.json()["detail"] == "需要提供修改后的答案"

    def test_modify_success(self, client, hitl):
        resp = client.post(
            "/api/advanced/review/r1/modify",
            json={"reviewer": "张三", "modified_answer": "改后答案"},
        )
        assert resp.json() == {"status": "success"}

    def test_reviewer_required(self, client, hitl):
        resp = client.post("/api/advanced/review/r1/approve", json={})
        assert resp.status_code == 422

    def test_statistics(self, client, hitl):
        resp = client.get("/api/advanced/review/statistics")
        assert resp.json() == {"status": "success", "data": {"pending": 1}}

    def test_internal_error_is_generic(self, client, monkeypatch):
        def boom():
            raise RuntimeError(SECRET)

        monkeypatch.setattr(advanced_api, "get_human_in_loop", boom)

        resp = client.get("/api/advanced/review/statistics")

        assert resp.status_code == 500
        assert "secret" not in resp.text
        assert resp.json()["message"] == "系统内部错误"
