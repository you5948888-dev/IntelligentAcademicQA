"""异常体系与异常工厂的确定性单测。"""

import json

import pytest

from app.core.exceptions import (
    BaseException,
    BusinessException,
    DatabaseException,
    ErrorCode,
    ExceptionFactory,
    ForbiddenException,
    LLMException,
    NotFoundException,
    RateLimitException,
    RetrievalException,
    UnauthorizedException,
    ValidationException,
)


class TestErrorCode:
    def test_common_codes(self):
        assert ErrorCode.UNKNOWN_ERROR == 1000
        assert ErrorCode.INVALID_PARAMS == 1001
        assert ErrorCode.NOT_FOUND == 1002
        assert ErrorCode.UNAUTHORIZED == 1003
        assert ErrorCode.FORBIDDEN == 1004
        assert ErrorCode.RATE_LIMITED == 1005


class TestExceptions:
    @pytest.mark.parametrize(
        "cls,status,code",
        [
            (BusinessException, 400, ErrorCode.UNKNOWN_ERROR),
            (NotFoundException, 404, ErrorCode.NOT_FOUND),
            (UnauthorizedException, 401, ErrorCode.UNAUTHORIZED),
            (ForbiddenException, 403, ErrorCode.FORBIDDEN),
            (RateLimitException, 429, ErrorCode.RATE_LIMITED),
            (ValidationException, 400, ErrorCode.INVALID_PARAMS),
            (LLMException, 503, ErrorCode.LLM_API_ERROR),
            (RetrievalException, 500, ErrorCode.RETRIEVAL_ERROR),
            (DatabaseException, 500, ErrorCode.DATABASE_ERROR),
        ],
    )
    def test_status_and_code(self, cls, status, code):
        exc = cls("测试")  # 传 message：BusinessException 的 message 为必填。
        assert exc.status_code == status
        assert exc.code == code
        assert exc.message == "测试"

    def test_to_dict_includes_detail(self):
        exc = BusinessException("msg", detail={"k": "v"})
        d = exc.to_dict()
        assert d["detail"] == {"k": "v"}
        assert d["message"] == "msg"

    def test_to_dict_omits_none_detail(self):
        assert "detail" not in BusinessException("m").to_dict()

    def test_to_response_json(self):
        resp = UnauthorizedException("no token").to_response()
        assert resp.status_code == 401
        body = json.loads(resp.body)
        assert body["code"] == ErrorCode.UNAUTHORIZED

    def test_is_exception(self):
        assert issubclass(BusinessException, BaseException)


class TestExceptionFactory:
    def test_business(self):
        e = ExceptionFactory.business("查询不能为空", ErrorCode.QUERY_EMPTY)
        assert isinstance(e, BusinessException)
        assert e.code == ErrorCode.QUERY_EMPTY

    def test_not_found(self):
        e = ExceptionFactory.not_found("文档不存在", detail={"doc_id": 1})
        assert isinstance(e, NotFoundException)
        assert e.detail == {"doc_id": 1}

    def test_validation_and_others(self):
        assert isinstance(ExceptionFactory.validation(), ValidationException)
        assert isinstance(ExceptionFactory.unauthorized(), UnauthorizedException)
        assert isinstance(ExceptionFactory.forbidden(), ForbiddenException)
        assert isinstance(ExceptionFactory.rate_limited(), RateLimitException)
        assert isinstance(ExceptionFactory.llm_error(), LLMException)
        assert isinstance(ExceptionFactory.retrieval_error(), RetrievalException)
        assert isinstance(ExceptionFactory.database_error(), DatabaseException)


class TestWrapException:
    def test_passthrough_base(self):
        exc = NotFoundException()
        assert ExceptionFactory.wrap_exception(exc) is exc

    def test_wraps_unknown_with_generic_detail(self):
        wrapped = ExceptionFactory.wrap_exception(RuntimeError("sensitive path info"))
        assert isinstance(wrapped, BaseException)
        assert wrapped.message == "系统内部错误"
        assert wrapped.code == ErrorCode.UNKNOWN_ERROR
        assert wrapped.detail == "系统内部错误"
        # 不向用户透传内部报错文本。
        assert "sensitive" not in wrapped.to_response().body.decode()
