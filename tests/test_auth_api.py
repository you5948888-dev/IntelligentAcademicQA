"""app/api/auth_api.py 认证API确定性单测。

AuthService 全部桩掉：不连真实数据库、不执行真实密码哈希。
重点覆盖：正常契约、入参校验、内部异常不外泄、业务文案保留。
"""

import logging
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import auth_api
from app.core.auth import require_auth
from app.middleware.exception_handler import register_exception_handlers

SECRET = "内部细节 /opt/secret/model"


@pytest.fixture
def app():
    application = FastAPI()
    register_exception_handlers(application)
    application.include_router(auth_api.router)
    return application


@pytest.fixture
def client(app):
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def auth_stubs(monkeypatch):
    """桩掉 AuthService，记录调用参数。"""
    user = SimpleNamespace(id=7, username="alice", nickname="爱丽丝", is_admin=False)
    state = {"user": user, "registered": []}

    monkeypatch.setattr(auth_api.AuthService, "authenticate_user", lambda u, p: state["user"])
    monkeypatch.setattr(auth_api.AuthService, "create_access_token", lambda data: "jwt-token")
    monkeypatch.setattr(auth_api.AuthService, "get_expire_minutes", lambda: 30)

    def fake_register(username, password, email=None, nickname=None):
        state["registered"].append(
            {"username": username, "password": password, "email": email, "nickname": nickname}
        )
        return SimpleNamespace(id=8, username=username, nickname=nickname or username)

    monkeypatch.setattr(auth_api.AuthService, "register_user", fake_register)
    return state


class TestLogin:
    def test_success(self, client, auth_stubs):
        resp = client.post("/api/auth/login", json={"username": "alice", "password": "secret123"})

        assert resp.status_code == 200
        data = resp.json()["data"]
        assert data["access_token"] == "jwt-token"
        assert data["expires_in"] == 1800
        assert data["user"]["username"] == "alice"

    def test_wrong_credentials_keeps_business_message(self, client, auth_stubs):
        auth_stubs["user"] = None

        resp = client.post("/api/auth/login", json={"username": "alice", "password": "secret123"})

        assert resp.status_code == 401
        assert resp.json()["detail"] == "用户名或密码错误"

    @pytest.mark.parametrize(
        "payload",
        [{"username": "al", "password": "secret123"}, {"username": "alice", "password": "123"}],
    )
    def test_rejects_invalid_input(self, client, auth_stubs, payload):
        resp = client.post("/api/auth/login", json=payload)
        assert resp.status_code == 422

    def test_internal_error_is_generic_and_logged(self, client, monkeypatch, caplog):
        def boom(username, password):
            raise RuntimeError(SECRET)

        monkeypatch.setattr(auth_api.AuthService, "authenticate_user", boom)

        with caplog.at_level(logging.ERROR):
            resp = client.post(
                "/api/auth/login", json={"username": "alice", "password": "secret123"}
            )

        assert resp.status_code == 500
        assert "secret" not in resp.text
        assert resp.json()["message"] == "系统内部错误"
        assert "登录失败" in caplog.text


class TestRegister:
    def test_success(self, client, auth_stubs):
        resp = client.post(
            "/api/auth/register",
            json={"username": "bob123", "password": "secret123", "nickname": "小博"},
        )

        assert resp.status_code == 200
        assert resp.json()["data"] == {"id": 8, "username": "bob123", "nickname": "小博"}
        assert auth_stubs["registered"][0]["username"] == "bob123"

    def test_duplicate_username_keeps_business_message(self, client, monkeypatch):
        monkeypatch.setattr(auth_api.AuthService, "register_user", lambda **kwargs: None)

        resp = client.post(
            "/api/auth/register", json={"username": "bob123", "password": "secret123"}
        )

        assert resp.status_code == 400
        assert resp.json()["detail"] == "用户名已存在"

    def test_rejects_short_username(self, client, auth_stubs):
        resp = client.post("/api/auth/register", json={"username": "ab", "password": "secret123"})
        assert resp.status_code == 422

    def test_internal_error_is_generic(self, client, monkeypatch):
        def boom(**kwargs):
            raise RuntimeError(SECRET)

        monkeypatch.setattr(auth_api.AuthService, "register_user", boom)

        resp = client.post(
            "/api/auth/register", json={"username": "bob123", "password": "secret123"}
        )

        assert resp.status_code == 500
        assert "secret" not in resp.text
        assert resp.json()["message"] == "系统内部错误"


class TestMeAndRefresh:
    def test_me_requires_auth(self, client):
        resp = client.get("/api/auth/me")
        assert resp.status_code == 401
        assert resp.json()["detail"] == "未认证"

    def test_me_returns_current_user(self, app, client):
        app.dependency_overrides[require_auth] = lambda: {
            "username": "alice",
            "user_id": 7,
            "is_admin": False,
        }

        resp = client.get("/api/auth/me")

        assert resp.status_code == 200
        assert resp.json()["data"]["username"] == "alice"

    def test_refresh_returns_new_token(self, app, client, auth_stubs):
        app.dependency_overrides[require_auth] = lambda: {
            "username": "alice",
            "user_id": 7,
            "is_admin": False,
        }

        resp = client.post("/api/auth/refresh")

        assert resp.status_code == 200
        assert resp.json()["data"]["access_token"] == "jwt-token"

    def test_refresh_internal_error_is_generic(self, app, client, monkeypatch):
        app.dependency_overrides[require_auth] = lambda: {
            "username": "alice",
            "user_id": 7,
            "is_admin": False,
        }

        def boom(data):
            raise RuntimeError(SECRET)

        monkeypatch.setattr(auth_api.AuthService, "create_access_token", boom)

        resp = client.post("/api/auth/refresh")

        assert resp.status_code == 500
        assert "secret" not in resp.text
        assert resp.json()["message"] == "系统内部错误"
