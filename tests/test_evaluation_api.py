"""app/api/evaluation_api.py RAG评估API确定性单测。

evaluate_rag / RAGEvaluator 全部桩掉：不执行真实指标计算。
"""

import logging

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import evaluation_api
from app.middleware.exception_handler import register_exception_handlers

SECRET = "内部细节 /opt/secret/model"


@pytest.fixture
def app():
    application = FastAPI()
    register_exception_handlers(application)
    application.include_router(evaluation_api.router)
    return application


@pytest.fixture
def client(app):
    return TestClient(app, raise_server_exceptions=False)


class TestEvaluateSingle:
    def test_success(self, client, monkeypatch):
        captured = {}

        def fake_evaluate_rag(query, answer, contexts, ground_truth=None):
            captured.update(
                {
                    "query": query,
                    "answer": answer,
                    "contexts": contexts,
                    "ground_truth": ground_truth,
                }
            )
            return {"overall_score": 0.8}

        monkeypatch.setattr(evaluation_api, "evaluate_rag", fake_evaluate_rag)

        resp = client.post(
            "/api/evaluation/evaluate",
            json={
                "query": "学分要求",
                "answer": "160学分",
                "contexts": ["培养方案"],
                "ground_truth": "160学分",
            },
        )

        assert resp.status_code == 200
        assert resp.json() == {"status": "success", "data": {"overall_score": 0.8}}
        assert captured["contexts"] == ["培养方案"]
        assert captured["ground_truth"] == "160学分"

    @pytest.mark.parametrize(
        "payload",
        [
            {"answer": "160学分", "contexts": ["x"]},
            {"query": "学分要求", "contexts": ["x"]},
            {"query": "学分要求", "answer": "160学分"},
        ],
    )
    def test_rejects_invalid_payload(self, client, monkeypatch, payload):
        called = []
        monkeypatch.setattr(
            evaluation_api, "evaluate_rag", lambda **kwargs: called.append(kwargs) or {}
        )

        resp = client.post("/api/evaluation/evaluate", json=payload)

        assert resp.status_code == 422
        assert called == []

    def test_internal_error_is_generic_and_logged(self, client, monkeypatch, caplog):
        def boom(**kwargs):
            raise RuntimeError(SECRET)

        monkeypatch.setattr(evaluation_api, "evaluate_rag", boom)

        with caplog.at_level(logging.ERROR):
            resp = client.post(
                "/api/evaluation/evaluate",
                json={"query": "q", "answer": "a", "contexts": ["c"]},
            )

        assert resp.status_code == 500
        assert "secret" not in resp.text
        assert resp.json()["message"] == "系统内部错误"
        assert "评估失败" in caplog.text


class TestEvaluateBatch:
    def test_success_builds_samples(self, client, monkeypatch):
        captured = {}

        class FakeEvaluator:
            def evaluate_batch(self, samples):
                captured["samples"] = samples
                return {"sample_count": len(samples), "average_scores": {}}

        monkeypatch.setattr(evaluation_api, "RAGEvaluator", FakeEvaluator)

        resp = client.post(
            "/api/evaluation/evaluate/batch",
            json={
                "samples": [
                    {"query": "q1", "answer": "a1", "contexts": ["c1"]},
                    {"query": "q2", "answer": "a2", "contexts": [], "ground_truth": "g2"},
                ]
            },
        )

        assert resp.status_code == 200
        assert resp.json()["data"]["sample_count"] == 2
        samples = captured["samples"]
        assert [s.query for s in samples] == ["q1", "q2"]
        assert samples[1].ground_truth == "g2"

    def test_empty_samples_still_succeeds(self, client, monkeypatch):
        class FakeEvaluator:
            def evaluate_batch(self, samples):
                return {"sample_count": len(samples)}

        monkeypatch.setattr(evaluation_api, "RAGEvaluator", FakeEvaluator)

        resp = client.post("/api/evaluation/evaluate/batch", json={"samples": []})

        assert resp.status_code == 200
        assert resp.json()["data"] == {"sample_count": 0}

    def test_missing_samples_rejected(self, client):
        resp = client.post("/api/evaluation/evaluate/batch", json={})
        assert resp.status_code == 422

    def test_internal_error_is_generic(self, client, monkeypatch):
        class BoomEvaluator:
            def evaluate_batch(self, samples):
                raise RuntimeError(SECRET)

        monkeypatch.setattr(evaluation_api, "RAGEvaluator", BoomEvaluator)

        resp = client.post(
            "/api/evaluation/evaluate/batch",
            json={"samples": [{"query": "q", "answer": "a", "contexts": ["c"]}]},
        )

        assert resp.status_code == 500
        assert "secret" not in resp.text
        assert resp.json()["message"] == "系统内部错误"


class TestMetrics:
    def test_returns_metric_descriptions(self, client):
        resp = client.get("/api/evaluation/metrics")

        body = resp.json()
        assert body["status"] == "success"
        assert set(body["data"]) == {"retrieval_metrics", "generation_metrics", "overall_score"}
        assert "faithfulness" in body["data"]["generation_metrics"]
