"""app/api/feedback_api.py 反馈与推荐API确定性单测。

FeedbackService / RecommendationService 全部桩掉：不触达真实数据库。
"""

import logging

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import feedback_api
from app.core import ExceptionFactory
from app.middleware.exception_handler import register_exception_handlers

SECRET = "内部细节 /opt/secret/model"


@pytest.fixture
def app():
    application = FastAPI()
    register_exception_handlers(application)
    application.include_router(feedback_api.router)
    return application


@pytest.fixture
def client(app):
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def calls(monkeypatch):
    """桩掉反馈/推荐服务，记录调用参数。"""
    recorded = []

    def recorder(name, result):
        def fake(*args, **kwargs):
            recorded.append({"name": name, "args": args, "kwargs": kwargs})
            return result

        return fake

    for name, result in {
        "submit_feedback": {"id": 1, "rating": 5},
        "get_feedback_statistics": {"total": 3},
        "get_recent_feedbacks": [{"id": 1}],
    }.items():
        monkeypatch.setattr(feedback_api.FeedbackService, name, recorder(name, result))

    for name, result in {
        "get_recommendations": [{"question": "学分要求"}],
        "get_similar_questions": [{"question": "相似问题"}],
    }.items():
        monkeypatch.setattr(feedback_api.RecommendationService, name, recorder(name, result))
    return recorded


class TestSubmitFeedback:
    def test_success(self, client, calls):
        resp = client.post(
            "/api/feedbacks",
            json={
                "message_id": 12,
                "user_id": 3,
                "rating": 5,
                "comment": "很有帮助",
                "feedback_type": "rating",
            },
        )

        assert resp.status_code == 200
        assert resp.json() == {"status": "success", "data": {"id": 1, "rating": 5}}
        assert calls[0]["kwargs"] == {
            "message_id": 12,
            "user_id": 3,
            "rating": 5,
            "comment": "很有帮助",
            "feedback_type": "rating",
        }

    @pytest.mark.parametrize(
        "payload",
        [
            {"rating": 5},
            {"message_id": 1, "rating": 9},
            {"message_id": 1, "feedback_type": "ghost"},
        ],
    )
    def test_rejects_invalid_payload(self, client, calls, payload):
        resp = client.post("/api/feedbacks", json=payload)
        assert resp.status_code == 422
        assert calls == []

    def test_business_exception_keeps_message(self, client, monkeypatch):
        def boom(**kwargs):
            raise ExceptionFactory.validation("评分必须在1-5之间")

        monkeypatch.setattr(feedback_api.FeedbackService, "submit_feedback", boom)

        resp = client.post("/api/feedbacks", json={"message_id": 1, "rating": 5})

        assert resp.status_code == 400
        assert resp.json()["message"] == "评分必须在1-5之间"

    def test_internal_error_is_generic_and_logged(self, client, monkeypatch, caplog):
        def boom(**kwargs):
            raise RuntimeError(SECRET)

        monkeypatch.setattr(feedback_api.FeedbackService, "submit_feedback", boom)

        with caplog.at_level(logging.ERROR):
            resp = client.post("/api/feedbacks", json={"message_id": 1, "rating": 5})

        assert resp.status_code == 500
        assert "secret" not in resp.text
        assert resp.json()["message"] == "系统内部错误"
        assert "提交反馈失败" in caplog.text


class TestFeedbackStatisticsAndRecent:
    def test_statistics(self, client, calls):
        resp = client.get("/api/feedbacks/statistics")
        assert resp.json() == {"status": "success", "data": {"total": 3}}

    def test_recent_defaults(self, client, calls):
        resp = client.get("/api/feedbacks/recent")

        assert resp.json()["data"] == [{"id": 1}]
        assert calls[0]["kwargs"] == {"limit": 50, "offset": 0}

    @pytest.mark.parametrize("limit", [0, 101])
    def test_recent_rejects_out_of_range_limit(self, client, calls, limit):
        resp = client.get("/api/feedbacks/recent", params={"limit": limit})
        assert resp.status_code == 422
        assert calls == []


class TestRecommendations:
    def test_recommendations_success(self, client, calls):
        resp = client.get("/api/recommendations", params={"conversation_id": 2, "limit": 3})

        assert resp.json()["data"] == [{"question": "学分要求"}]
        assert calls[0]["kwargs"] == {"conversation_id": 2, "limit": 3}

    @pytest.mark.parametrize("limit", [0, 11])
    def test_recommendations_reject_out_of_range_limit(self, client, calls, limit):
        resp = client.get("/api/recommendations", params={"limit": limit})
        assert resp.status_code == 422
        assert calls == []

    def test_similar_requires_question(self, client, calls):
        resp = client.get("/api/recommendations/similar")
        assert resp.status_code == 422
        assert calls == []

    def test_similar_success(self, client, calls):
        resp = client.get("/api/recommendations/similar", params={"question": "毕业学分"})

        assert resp.json()["data"] == [{"question": "相似问题"}]
        assert calls[0]["kwargs"] == {"question": "毕业学分", "limit": 5}

    def test_similar_internal_error_is_generic(self, client, monkeypatch):
        def boom(question, limit):
            raise RuntimeError(SECRET)

        monkeypatch.setattr(feedback_api.RecommendationService, "get_similar_questions", boom)

        resp = client.get("/api/recommendations/similar", params={"question": "毕业学分"})

        assert resp.status_code == 500
        assert "secret" not in resp.text
        assert resp.json()["message"] == "系统内部错误"
