"""enterprise/audit.py 审计日志（记录、过滤、统计、用户活动）确定性单测。"""

import json

import pytest

import app.enterprise.audit as audit_mod
from app.enterprise.audit import (
    AuditAction,
    AuditLevel,
    AuditLog,
    AuditLogger,
    audit_logger,
    log_audit,
)


@pytest.fixture
def fresh_logger(monkeypatch):
    """重置 AuditLogger 单例状态并让模块级便捷函数指向新实例，隔离测试。"""
    AuditLogger._instance = None
    logger = AuditLogger()
    monkeypatch.setattr(audit_mod, "audit_logger", logger)
    yield logger
    logger.logs = []
    logger.stats = {"total": 0, "by_action": {}, "by_level": {}, "errors": 0}
    AuditLogger._instance = None


class TestAuditLog:
    def test_to_dict(self):
        log = AuditLog(
            id="abc12345",
            timestamp=1000.0,
            action=AuditAction.USER_LOGIN,
            level=AuditLevel.INFO,
            user_id="u1",
            resource_type="user",
            resource_id="1",
            details={"ip": "1.2.3.4"},
            ip_address="1.2.3.4",
            user_agent="pytest",
        )
        d = log.to_dict()
        assert d["action"] == "user.login"
        assert d["level"] == "info"
        assert d["details"] == {"ip": "1.2.3.4"}

    def test_to_json(self):
        log = AuditLog(
            id="abc12345",
            timestamp=1000.0,
            action=AuditAction.CONVERSATION_CREATE,
            level=AuditLevel.INFO,
            user_id="u1",
            resource_type=None,
            resource_id=None,
            details={},
            ip_address=None,
            user_agent=None,
            status="error",
            error_message="boom",
        )
        parsed = json.loads(log.to_json())
        assert parsed["status"] == "error"
        assert parsed["error_message"] == "boom"
        assert parsed["action"] == "conversation.create"


class TestAuditLoggerLog:
    def test_log_returns_id_and_appends(self, fresh_logger):
        rid = fresh_logger.log(
            action=AuditAction.USER_LOGIN,
            user_id="u1",
            details={"ip": "1.2.3.4"},
        )
        assert len(rid) == 8
        assert len(fresh_logger.logs) == 1
        assert fresh_logger.logs[0].user_id == "u1"

    def test_stats_updated(self, fresh_logger):
        fresh_logger.log(action=AuditAction.USER_LOGIN, level=AuditLevel.INFO, user_id="u1")
        fresh_logger.log(action=AuditAction.USER_LOGIN, level=AuditLevel.ERROR, user_id="u1")
        assert fresh_logger.stats["total"] == 2
        assert fresh_logger.stats["by_action"]["user.login"] == 2
        assert fresh_logger.stats["by_level"]["info"] == 1
        assert fresh_logger.stats["by_level"]["error"] == 1
        assert fresh_logger.stats["errors"] == 0  # status 未置 error 不计错误

    def test_error_status_increments_errors(self, fresh_logger):
        fresh_logger.log(
            action=AuditAction.USER_UPDATE,
            level=AuditLevel.ERROR,
            user_id="u1",
            status="error",
            error_message="boom",
        )
        assert fresh_logger.stats["errors"] == 1

    def test_log_trims_when_over_max(self, fresh_logger):
        fresh_logger.max_logs = 3
        for i in range(5):
            fresh_logger.log(action=AuditAction.USER_LOGIN, user_id=f"u{i}")
        assert len(fresh_logger.logs) == 3


class TestGetLogs:
    def test_filter_by_action_user_level(self, fresh_logger):
        fresh_logger.log(action=AuditAction.USER_LOGIN, user_id="u1", level=AuditLevel.INFO)
        fresh_logger.log(action=AuditAction.USER_LOGOUT, user_id="u1", level=AuditLevel.INFO)
        fresh_logger.log(action=AuditAction.USER_LOGIN, user_id="u2", level=AuditLevel.WARNING)

        only_login = fresh_logger.get_logs(action=AuditAction.USER_LOGIN)
        assert len(only_login) == 2

        only_u1 = fresh_logger.get_logs(user_id="u1")
        assert len(only_u1) == 2

        only_warn = fresh_logger.get_logs(level=AuditLevel.WARNING)
        assert len(only_warn) == 1

        combo = fresh_logger.get_logs(action=AuditAction.USER_LOGIN, user_id="u1")
        assert len(combo) == 1

    def test_limit_and_offset(self, fresh_logger):
        for _ in range(5):
            fresh_logger.log(action=AuditAction.QUERY_SUBMIT, user_id="u1")
        page = fresh_logger.get_logs(limit=2, offset=0)
        assert len(page) == 2
        page2 = fresh_logger.get_logs(limit=2, offset=2)
        assert len(page2) == 2
        # 分页不重叠：两页返回不同日志
        assert {p["id"] for p in page}.isdisjoint({p["id"] for p in page2})


class TestHelpers:
    def test_get_user_activity(self, fresh_logger):
        fresh_logger.log(action=AuditAction.QUERY_SUBMIT, user_id="u1")
        fresh_logger.log(action=AuditAction.QUERY_SUBMIT, user_id="u2")
        activity = fresh_logger.get_user_activity("u1")
        assert len(activity) == 1
        assert activity[0]["user_id"] == "u1"

    def test_log_audit_convenience(self, fresh_logger):
        rid = log_audit(action=AuditAction.KNOWLEDGE_UPLOAD, user_id="u1", details={"n": 1})
        assert len(rid) == 8
        assert len(fresh_logger.logs) == 1

    def test_get_stats(self, fresh_logger):
        fresh_logger.log(action=AuditAction.USER_LOGIN, user_id="u1")
        assert fresh_logger.get_stats()["total"] == 1

    def test_global_audit_logger_exists(self):
        assert isinstance(audit_logger, AuditLogger)

    def test_enum_values(self):
        assert AuditAction.SYSTEM_REINDEX == "system.reindex"
        assert AuditLevel.CRITICAL == "critical"
