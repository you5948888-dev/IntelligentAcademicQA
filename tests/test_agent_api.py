"""app/api/agent_api.py 智能体管理API确定性单测。

QAService 与 get_config 全部桩掉：不触达真实路由/配置加载。
"""

import logging

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import agent_api
from app.middleware.exception_handler import register_exception_handlers

SECRET = "内部细节 /opt/secret/model"


@pytest.fixture
def app():
    application = FastAPI()
    register_exception_handlers(application)
    application.include_router(agent_api.router)
    return application


@pytest.fixture
def client(app):
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def calls(monkeypatch):
    """桩掉 QAService 静态方法，记录调用参数。"""
    recorded = []

    def recorder(name, result):
        def fake(*args, **kwargs):
            recorded.append({"name": name, "args": args, "kwargs": kwargs})
            return result

        return fake

    for name, result in {
        "get_agents_info": [{"name": "qa"}],
        "get_routing_info": {"mode": "simple"},
        "update_routing_config": {"enabled": True, "mode": "auto"},
    }.items():
        monkeypatch.setattr(agent_api.QAService, name, recorder(name, result))
    return recorded


class TestAgents:
    def test_list_agents(self, client, calls):
        resp = client.get("/api/agents")
        assert resp.json() == {"status": "success", "data": [{"name": "qa"}]}

    def test_list_agents_internal_error_is_generic_and_logged(self, client, monkeypatch, caplog):
        def boom():
            raise RuntimeError(SECRET)

        monkeypatch.setattr(agent_api.QAService, "get_agents_info", boom)

        with caplog.at_level(logging.ERROR):
            resp = client.get("/api/agents")

        assert resp.status_code == 500
        assert "secret" not in resp.text
        assert resp.json()["message"] == "系统内部错误"
        assert "获取智能体列表失败" in caplog.text


class TestRoutingTest:
    def test_success(self, client, calls):
        resp = client.get("/api/agents/routing/test", params={"query": "学分要求"})

        assert resp.json() == {"status": "success", "data": {"mode": "simple"}}
        assert calls[0]["args"] == ("学分要求",)

    def test_requires_query(self, client, calls):
        resp = client.get("/api/agents/routing/test")
        assert resp.status_code == 422
        assert calls == []

    def test_internal_error_is_generic(self, client, monkeypatch):
        def boom(query):
            raise RuntimeError(SECRET)

        monkeypatch.setattr(agent_api.QAService, "get_routing_info", boom)

        resp = client.get("/api/agents/routing/test", params={"query": "对比专业"})

        assert resp.status_code == 500
        assert "secret" not in resp.text
        assert resp.json()["message"] == "系统内部错误"


class TestRoutingConfig:
    def test_get_config(self, client, monkeypatch):
        monkeypatch.setattr("app.core.get_config", lambda key, default=None: {"enabled": True})

        resp = client.get("/api/agents/routing/config")

        assert resp.json() == {"status": "success", "data": {"enabled": True}}

    def test_get_config_internal_error_is_generic(self, client, monkeypatch):
        def boom(key, default=None):
            raise RuntimeError(SECRET)

        monkeypatch.setattr("app.core.get_config", boom)

        resp = client.get("/api/agents/routing/config")

        assert resp.status_code == 500
        assert "secret" not in resp.text
        assert resp.json()["message"] == "系统内部错误"

    def test_update_config(self, client, calls):
        resp = client.put(
            "/api/agents/routing/config",
            json={"enabled": True, "mode": "auto", "threshold": 0.5, "agents": ["qa"]},
        )

        assert resp.json()["data"] == {"enabled": True, "mode": "auto"}
        assert calls[0]["kwargs"] == {
            "enabled": True,
            "mode": "auto",
            "threshold": 0.5,
            "agents": ["qa"],
        }

    @pytest.mark.parametrize("payload", [{"mode": "ghost"}, {"threshold": 1.5}])
    def test_update_rejects_invalid_payload(self, client, calls, payload):
        resp = client.put("/api/agents/routing/config", json=payload)
        assert resp.status_code == 422
        assert calls == []

    def test_update_internal_error_is_generic(self, client, monkeypatch):
        def boom(**kwargs):
            raise RuntimeError(SECRET)

        monkeypatch.setattr(agent_api.QAService, "update_routing_config", boom)

        resp = client.put("/api/agents/routing/config", json={"enabled": False})

        assert resp.status_code == 500
        assert "secret" not in resp.text
        assert resp.json()["message"] == "系统内部错误"


class TestRoutingExamples:
    def test_returns_static_examples(self, client):
        resp = client.get("/api/agents/routing/examples")

        body = resp.json()
        assert body["status"] == "success"
        assert len(body["data"]) == 5
        assert {"type", "query", "expected_mode", "reason"} <= set(body["data"][0])
