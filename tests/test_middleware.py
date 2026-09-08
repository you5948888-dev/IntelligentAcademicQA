"""中间件（统一异常处理 + 请求日志/请求ID）的集成单测（最小 FastAPI + TestClient）。"""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.exceptions import (
    ErrorCode,
    UnauthorizedException,
)
from app.middleware.exception_handler import register_exception_handlers
from app.middleware.request_logging import register_request_logging


@pytest.fixture
def client():
    app = FastAPI()

    @app.get("/ok")
    def ok():
        return {"ok": True}

    @app.get("/unauthorized")
    def unauthorized():
        raise UnauthorizedException("需要登录")

    @app.get("/bad-param")
    def bad_param():
        raise ValueError("参数 x 非法")

    @app.get("/boom")
    def boom():
        raise RuntimeError("secret-internal-detail-abc")  # 内部细节，不得外泄

    # 统一异常处理应置于最内层，确保路由异常先命中业务 handler。
    register_exception_handlers(app)
    register_request_logging(app)
    return TestClient(app, raise_server_exceptions=False)


class TestRequestLogging:
    def test_response_has_request_id(self, client):
        resp = client.get("/ok")
        assert resp.status_code == 200
        rid = resp.headers.get("x-request-id")
        assert rid and len(rid) > 0

    def test_request_id_differs_between_requests(self, client):
        a = client.get("/ok").headers.get("x-request-id")
        b = client.get("/ok").headers.get("x-request-id")
        assert a != b


class TestExceptionHandler:
    def test_base_exception_mapped(self, client):
        resp = client.get("/unauthorized")
        assert resp.status_code == 401
        body = resp.json()
        assert body["code"] == ErrorCode.UNAUTHORIZED
        assert body["message"] == "需要登录"

    def test_value_error_maps_to_400(self, client):
        resp = client.get("/bad-param")
        assert resp.status_code == 400
        assert resp.json()["code"] == ErrorCode.INVALID_PARAMS
        assert "参数 x 非法" in resp.json()["message"]

    def test_generic_exception_generic_message(self, client):
        resp = client.get("/boom")
        assert resp.status_code == 500
        body = resp.json()
        assert body["message"] == "服务器内部错误，请稍后重试"
        assert body["code"] == ErrorCode.UNKNOWN_ERROR

    def test_internal_detail_not_leaked(self, client):
        resp = client.get("/boom")
        assert "secret-internal-detail" not in resp.text

    def test_error_response_has_request_id(self, client):
        resp = client.get("/boom")
        body = resp.json()
        # 500 响应在 body 携带 request_id 用于错误关联（头部 X-Request-ID 仅在正常路径设置）。
        assert isinstance(body.get("request_id"), str) and body["request_id"]
