"""API 路由确定性单测（chat_api / enterprise_api）。

原则：
- 不启动真实服务、不触达真实 LLM/向量库/数据库，全部桩注入。
- 只覆盖主链路契约：入参校验、错误文案不外泄内部细节、SSE 分片协议、路由注册。
"""

import asyncio
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.api import chat_api  # noqa: E402
from app.memory.conversation_memory import ConversationMemory  # noqa: E402


@pytest.fixture
def client(monkeypatch):
    """最小 chat 应用 + 可用模型桩。"""
    monkeypatch.setattr(chat_api, "conversation_memory", ConversationMemory())
    monkeypatch.setattr(chat_api, "create_llm", lambda model=None: object())
    app = FastAPI()
    app.include_router(chat_api.router)
    return TestClient(app, raise_server_exceptions=False)


class TestChatStreamValidation:
    def test_empty_query_rejected(self, client):
        resp = client.post("/chat/stream", json={"query": "   "})
        assert resp.status_code == 400
        assert resp.json()["detail"] == "问题不能为空"

    def test_too_long_query_rejected(self, client):
        resp = client.post("/chat/stream", json={"query": "问" * (chat_api.MAX_QUERY_LENGTH + 1)})
        assert resp.status_code == 400
        assert str(chat_api.MAX_QUERY_LENGTH) in resp.json()["detail"]

    def test_query_at_limit_is_accepted(self, client, monkeypatch):
        monkeypatch.setattr("rag_eval_cache.invoke_rag", _fake_invoke_rag())
        resp = client.post("/chat/stream", json={"query": "问" * chat_api.MAX_QUERY_LENGTH})
        assert resp.status_code == 200

    def test_model_switch_failure_is_generic_500(self, client, monkeypatch):
        def boom(model=None):
            raise RuntimeError("内部模型配置密钥 abc123")

        monkeypatch.setattr(chat_api, "create_llm", boom)
        resp = client.post("/chat/stream", json={"query": "学分要求"})

        assert resp.status_code == 500
        # 内部异常细节只进日志，不得通过响应体外泄。
        assert "abc123" not in resp.text
        assert resp.json()["detail"] == "模型服务暂不可用，请稍后重试"


def _fake_invoke_rag(calls=None):
    """invoke_rag 桩：记录入参并以 SSE 分片返回。"""

    async def invoke_rag(query, conversation_id, history, options=None):
        if calls is not None:
            calls.append(
                {
                    "query": query,
                    "conversation_id": conversation_id,
                    "history": list(history),
                    "options": options,
                }
            )
        yield "模型回答"

    return invoke_rag


class TestChatStreamSuccess:
    def test_streams_chunks_with_default_conversation_id(self, client, monkeypatch):
        calls = []
        monkeypatch.setattr("rag_eval_cache.invoke_rag", _fake_invoke_rag(calls))

        resp = client.post("/chat/stream", json={"query": "学分要求"})

        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        assert "data: 模型回答\n\n" in resp.text
        assert calls[0]["conversation_id"] == 1

    def test_history_comes_from_conversation_memory(self, client, monkeypatch):
        calls = []
        monkeypatch.setattr("rag_eval_cache.invoke_rag", _fake_invoke_rag(calls))
        chat_api.conversation_memory.record_turn(8, "上一轮问题", "上一轮回答")

        client.post("/chat/stream", json={"query": "追问", "conversation_id": 8})

        assert calls[0]["conversation_id"] == 8
        assert calls[0]["history"] == [
            {"role": "user", "content": "上一轮问题"},
            {"role": "ai", "content": "上一轮回答"},
        ]


class TestModelsAvailable:
    def test_returns_model_list(self, client, monkeypatch):
        monkeypatch.setattr(chat_api, "list_available_models", lambda: [{"id": "qwen"}])

        resp = client.get("/models/available")

        assert resp.status_code == 200
        assert resp.json() == {"status": "success", "data": [{"id": "qwen"}]}


def _endpoint(app: FastAPI, path: str):
    for route in app.routes:
        if getattr(route, "path", None) == path:
            return route.endpoint
    raise AssertionError(f"route {path} not found")


class TestEnterpriseRoutesRegistered:
    """企业级审计/限流此前有骨架但未挂载，这里锁住主应用已注册。"""

    def test_create_app_registers_enterprise_paths(self):
        import app.main as main

        paths = {r.path for r in main.create_app().routes}

        assert "/api/enterprise/audit/stats" in paths
        assert "/api/enterprise/audit/logs" in paths
        assert "/api/enterprise/rate-limiters/stats" in paths
        assert "/api/enterprise/metrics" in paths

    def test_audit_stats_endpoint_reachable(self):
        import app.main as main

        handler = _endpoint(main.create_app(), "/api/enterprise/audit/stats")
        payload = asyncio.run(handler())

        assert payload["status"] == "success"
        assert isinstance(payload["data"], dict)

    def test_rate_limiter_stats_endpoint_reachable(self):
        import app.main as main

        handler = _endpoint(main.create_app(), "/api/enterprise/rate-limiters/stats")
        payload = asyncio.run(handler())

        assert payload["status"] == "success"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
