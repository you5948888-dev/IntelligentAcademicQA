"""API 路由确定性单测（chat_api / enterprise_api）。

原则：
- 不启动真实服务、不触达真实 LLM/向量库/数据库，全部桩注入。
- 只覆盖主链路契约：入参校验、错误文案不外泄内部细节、SSE 分片协议、路由注册。
"""

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.api import (
    chat_api,  # noqa: E402
    enterprise_api,  # noqa: E402
)
from app.enterprise import AuditAction, AuditLevel, Permission  # noqa: E402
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


class _StubComponent:
    """企业级组件桩：健康检查与统计数据均为固定值。"""

    def __init__(self, health, stats):
        self._health = health
        self.stats = stats
        self.health_calls = 0

    def health_check(self):
        self.health_calls += 1
        return self._health

    def get_stats(self):
        return self.stats


class _StubRBAC:
    def __init__(self):
        self.roles = [{"name": "user", "description": "普通用户", "permissions": ["user:read"]}]
        self.permissions = {Permission.USER_READ, Permission.CONVERSATION_READ}
        self.assign_result = True
        self.assigned = []

    def get_all_roles(self):
        return self.roles

    def assign_role(self, user_id, role_name):
        self.assigned.append((user_id, role_name))
        return self.assign_result

    def get_user_roles(self, user_id):
        return ["user"]

    def get_user_permissions(self, user_id):
        return self.permissions


class _StubAudit:
    def __init__(self):
        self.log_calls = []
        self.query_calls = []
        self.logs = []
        self.activity = []
        self.stats = {"total": 3, "errors": 0}

    def log(self, **kwargs):
        self.log_calls.append(kwargs)
        return "log-1"

    def get_logs(self, **kwargs):
        self.query_calls.append(kwargs)
        return self.logs

    def get_stats(self):
        return self.stats

    def get_user_activity(self, user_id, limit):
        self.query_calls.append({"user_id": user_id, "limit": limit})
        return self.activity


class _StubBreaker:
    def __init__(self):
        self.reset_calls = 0

    def reset(self):
        self.reset_calls += 1


class _StubCircuitManager:
    def __init__(self):
        self.breakers = {"api": _StubBreaker()}
        self.stats = {"api": {"state": "closed"}}

    def get_all_stats(self):
        return self.stats


@pytest.fixture
def enterprise_stubs(monkeypatch):
    """替换企业级组件单例，隔离真实数据库/Redis/消息队列。"""
    stubs = SimpleNamespace(
        rbac=_StubRBAC(),
        audit=_StubAudit(),
        db=_StubComponent({"connected": True}, {"pool_size": 5}),
        redis=_StubComponent({"connected": True}, {"hits": 1}),
        mq=_StubComponent({"connected": True}, {"queued": 0}),
        limiter=_StubComponent({"allowed": 3}, {"total": 3}),
        circuit=_StubCircuitManager(),
    )
    for name, obj in [
        ("rbac_manager", stubs.rbac),
        ("audit_logger", stubs.audit),
        ("db_manager", stubs.db),
        ("redis_manager", stubs.redis),
        ("message_queue", stubs.mq),
        ("rate_limiter", stubs.limiter),
        ("circuit_manager", stubs.circuit),
    ]:
        monkeypatch.setattr(enterprise_api, name, obj)
    return stubs


@pytest.fixture
def enterprise_client(enterprise_stubs):
    """只挂载企业级路由的最小应用，走真实的 FastAPI 依赖注入与入参校验。"""
    app = FastAPI()
    app.include_router(enterprise_api.router)
    return TestClient(app, raise_server_exceptions=False)


class TestEnterpriseHealthAndMetrics:
    def test_health_check_aggregates_components(self, enterprise_client, enterprise_stubs):
        resp = enterprise_client.get("/api/enterprise/health")

        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "healthy"
        assert set(body["components"]) == {"database", "redis", "message_queue"}
        assert enterprise_stubs.db.health_calls == 1

    def test_metrics_exposes_all_subsystems(self, enterprise_client, enterprise_stubs):
        resp = enterprise_client.get("/api/enterprise/metrics")

        assert resp.status_code == 200
        body = resp.json()
        assert set(body) == {
            "database",
            "redis",
            "message_queue",
            "audit",
            "rate_limiter",
            "circuit_breakers",
        }
        assert body["database"] == {"pool_size": 5}
        assert body["audit"] == enterprise_stubs.audit.stats


class TestEnterpriseRBAC:
    def test_list_roles(self, enterprise_client, enterprise_stubs):
        resp = enterprise_client.get("/api/enterprise/rbac/roles")

        assert resp.status_code == 200
        assert resp.json() == {"status": "success", "data": enterprise_stubs.rbac.roles}

    def test_user_permissions_are_serialized_as_values(self, enterprise_client):
        resp = enterprise_client.get("/api/enterprise/rbac/user/u1/permissions")

        assert resp.status_code == 200
        data = resp.json()["data"]
        assert data["user_id"] == "u1"
        assert data["roles"] == ["user"]
        assert set(data["permissions"]) == {
            Permission.USER_READ.value,
            Permission.CONVERSATION_READ.value,
        }

    def test_assign_role_writes_audit_log(self, enterprise_client, enterprise_stubs):
        resp = enterprise_client.post(
            "/api/enterprise/rbac/assign", json={"user_id": "u1", "role_name": "admin"}
        )

        assert resp.status_code == 200
        assert resp.json() == {"status": "success"}
        assert enterprise_stubs.rbac.assigned == [("u1", "admin")]
        assert len(enterprise_stubs.audit.log_calls) == 1
        entry = enterprise_stubs.audit.log_calls[0]
        assert entry["action"] is AuditAction.USER_UPDATE
        assert entry["user_id"] == "u1"
        assert entry["details"] == {"role": "admin"}

    def test_assign_unknown_role_returns_400_without_audit(
        self, enterprise_client, enterprise_stubs
    ):
        enterprise_stubs.rbac.assign_result = False

        resp = enterprise_client.post(
            "/api/enterprise/rbac/assign", json={"user_id": "u1", "role_name": "ghost"}
        )

        assert resp.status_code == 400
        assert resp.json()["detail"] == "角色不存在"
        assert enterprise_stubs.audit.log_calls == []

    def test_assign_requires_both_fields(self, enterprise_client, enterprise_stubs):
        resp = enterprise_client.post("/api/enterprise/rbac/assign", json={"user_id": "u1"})

        assert resp.status_code == 422
        assert enterprise_stubs.rbac.assigned == []


class TestEnterpriseAuditEndpoints:
    def test_logs_convert_filters_to_enums(self, enterprise_client, enterprise_stubs):
        enterprise_stubs.audit.logs = [{"id": "log-1", "action": "user.login"}]

        resp = enterprise_client.get(
            "/api/enterprise/audit/logs",
            params={
                "action": "user.login",
                "user_id": "u1",
                "level": "warning",
                "limit": 5,
                "offset": 2,
            },
        )

        assert resp.status_code == 200
        assert resp.json() == {"status": "success", "data": enterprise_stubs.audit.logs}
        assert enterprise_stubs.audit.query_calls == [
            {
                "action": AuditAction.USER_LOGIN,
                "user_id": "u1",
                "level": AuditLevel.WARNING,
                "limit": 5,
                "offset": 2,
            }
        ]

    def test_logs_default_filters(self, enterprise_client, enterprise_stubs):
        enterprise_client.get("/api/enterprise/audit/logs")

        assert enterprise_stubs.audit.query_calls == [
            {"action": None, "user_id": None, "level": None, "limit": 100, "offset": 0}
        ]

    @pytest.mark.parametrize("limit", [0, 1001])
    def test_logs_reject_out_of_range_limit(self, enterprise_client, enterprise_stubs, limit):
        resp = enterprise_client.get("/api/enterprise/audit/logs", params={"limit": limit})

        assert resp.status_code == 422
        assert enterprise_stubs.audit.query_calls == []

    @pytest.mark.parametrize("params", [{"action": "nope"}, {"level": "nope"}])
    def test_logs_reject_unknown_enum_value(self, enterprise_client, enterprise_stubs, params):
        # 非法枚举值应在入口被拦下（422），不得穿透成 500。
        resp = enterprise_client.get("/api/enterprise/audit/logs", params=params)

        assert resp.status_code == 422
        assert enterprise_stubs.audit.query_calls == []

    def test_stats(self, enterprise_client, enterprise_stubs):
        resp = enterprise_client.get("/api/enterprise/audit/stats")

        assert resp.status_code == 200
        assert resp.json() == {"status": "success", "data": enterprise_stubs.audit.stats}

    def test_user_activity_passes_limit(self, enterprise_client, enterprise_stubs):
        enterprise_stubs.audit.activity = [{"id": "log-1"}]

        resp = enterprise_client.get("/api/enterprise/audit/user/u1/activity", params={"limit": 7})

        assert resp.status_code == 200
        assert resp.json()["data"] == enterprise_stubs.audit.activity
        assert enterprise_stubs.audit.query_calls == [{"user_id": "u1", "limit": 7}]


class TestEnterpriseCircuitAndRateLimiter:
    def test_list_circuit_breakers(self, enterprise_client, enterprise_stubs):
        resp = enterprise_client.get("/api/enterprise/circuit-breakers")

        assert resp.status_code == 200
        assert resp.json() == {"status": "success", "data": enterprise_stubs.circuit.stats}

    def test_reset_known_breaker(self, enterprise_client, enterprise_stubs):
        resp = enterprise_client.post("/api/enterprise/circuit-breakers/api/reset")

        assert resp.status_code == 200
        assert resp.json() == {"status": "success"}
        assert enterprise_stubs.circuit.breakers["api"].reset_calls == 1

    def test_reset_unknown_breaker_returns_404(self, enterprise_client):
        resp = enterprise_client.post("/api/enterprise/circuit-breakers/ghost/reset")

        assert resp.status_code == 404
        assert resp.json()["detail"] == "熔断器不存在"

    def test_rate_limiter_stats(self, enterprise_client, enterprise_stubs):
        resp = enterprise_client.get("/api/enterprise/rate-limiters/stats")

        assert resp.status_code == 200
        assert resp.json() == {"status": "success", "data": enterprise_stubs.limiter.stats}


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
