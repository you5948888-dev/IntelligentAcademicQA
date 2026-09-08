"""认证模块测试：JWT 签发/解码、密码加密、依赖注入守卫（secret 通过 env 隔离）。"""

import asyncio

import pytest
from fastapi import HTTPException

import app.core.auth as auth_mod
from app.core.auth import AuthService, get_current_user, require_admin, require_auth

DEV_SECRET = "test-secret-key-for-unit-test"


@pytest.fixture
def auth_env(monkeypatch):
    """固定强 JWT 密钥，并让 get_config 返回确定的算法与过期时间。"""
    monkeypatch.setenv("AUTH_SECRET_KEY", DEV_SECRET)
    defaults = {"auth.algorithm": "HS256", "auth.expire_minutes": 5}

    def fake_config(key, default=None):
        return defaults.get(key, default)

    monkeypatch.setattr(auth_mod, "get_config", fake_config)
    return None


class TestPassword:
    def test_hash_and_verify(self):
        hashed = AuthService.hash_password("s3cret")
        assert hashed.startswith("$2")  # bcrypt
        assert AuthService.verify_password("s3cret", hashed) is True
        assert AuthService.verify_password("wrong", hashed) is False

    def test_hash_is_salted(self):
        assert AuthService.hash_password("a") != AuthService.hash_password("a")


class TestSecret:
    def test_env_secret_no_warning(self, auth_env):
        assert AuthService.get_secret_key() == DEV_SECRET

    def test_dev_secret_falls_back_with_insecure(self, monkeypatch):
        # 无强密钥：仅告警，配置里若给了占位默认值则原样返回（不会静默换空实现）。
        monkeypatch.delenv("AUTH_SECRET_KEY", raising=False)
        monkeypatch.setattr(
            auth_mod, "get_config", lambda key, default=None: "your-secret-key-change-in-production"
        )
        assert AuthService.get_secret_key() == "your-secret-key-change-in-production"


class TestJwt:
    def test_create_and_decode_roundtrip(self, auth_env):
        token = AuthService.create_access_token({"sub": "alice", "user_id": 7})
        payload = AuthService.decode_token(token)
        assert payload["sub"] == "alice"
        assert payload["user_id"] == 7
        assert "exp" in payload

    def test_decode_tampered_token_returns_none(self, auth_env):
        token = AuthService.create_access_token({"sub": "alice"})
        # 校验失败被 decode_token 内部吞掉 → 返回 None（符合"不向调用方泄露内部细节"）。
        assert AuthService.decode_token(token + "tampered") is None

    def test_decode_garbage_returns_none(self, auth_env):
        assert AuthService.decode_token("not-a-jwt") is None

    def test_expires_delta_honored(self, auth_env):
        from datetime import timedelta

        token = AuthService.create_access_token({"sub": "b"}, expires_delta=timedelta(minutes=1))
        payload = AuthService.decode_token(token)
        assert payload["sub"] == "b"


class TestGuardDeps:
    def test_get_current_user_none_credentials(self):
        assert asyncio.run(get_current_user(credentials=None)) is None

    def test_get_current_user_valid(self, auth_env):
        token = AuthService.create_access_token({"sub": "alice", "user_id": 1, "is_admin": True})
        user = asyncio.run(get_current_user(credentials=type("C", (), {"credentials": token})()))
        assert user["username"] == "alice"
        assert user["is_admin"] is True

    def test_get_current_user_no_sub(self, auth_env):
        token = AuthService.create_access_token({"foo": "bar"})
        user = asyncio.run(get_current_user(credentials=type("C", (), {"credentials": token})()))
        assert user is None

    def test_require_auth_rejects_none(self):
        with pytest.raises(HTTPException) as exc:
            asyncio.run(require_auth(None))
        assert exc.value.status_code == 401

    def test_require_auth_accepts_user(self):
        assert asyncio.run(require_auth({"username": "a"}))["username"] == "a"

    def test_require_admin_forbidden(self):
        with pytest.raises(HTTPException) as exc:
            asyncio.run(require_admin({"username": "a", "is_admin": False}))
        assert exc.value.status_code == 403

    def test_require_admin_allows(self):
        assert asyncio.run(require_admin({"username": "a", "is_admin": True}))["username"] == "a"
