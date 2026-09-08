"""core/response.py 统一响应与输入清理的确定性单测。"""

import json

from app.core.response import (
    ApiResponse,
    sanitize_input,
    validate_request,
)


def _body(resp):
    return json.loads(resp.body)


class TestSuccess:
    def test_defaults(self):
        body = _body(ApiResponse.success())
        assert body["status"] == "success"
        assert body["message"] == "success"
        assert body["data"] is None

    def test_with_data_and_code(self):
        resp = ApiResponse.success(data={"k": 1}, message="ok", code=201)
        assert resp.status_code == 201
        assert _body(resp)["data"] == {"k": 1}


class TestError:
    def test_defaults(self):
        body = _body(ApiResponse.error())
        assert body["status"] == "error"
        assert body["message"] == "error"

    def test_with_detail_and_error_code(self):
        resp = ApiResponse.error(message="boom", code=422, detail={"f": 1}, error_code=1234)
        assert resp.status_code == 422
        body = _body(resp)
        assert body["detail"] == {"f": 1}
        assert body["error_code"] == 1234

    def test_omits_optional_when_falsy(self):
        body = _body(ApiResponse.error(message="m"))
        assert "detail" not in body
        assert "error_code" not in body


class TestPaginated:
    def test_pagination_math(self):
        resp = ApiResponse.paginated(data=[1, 2], total=25, page=2, page_size=10)
        body = _body(resp)
        assert resp.status_code == 200
        assert body["pagination"] == {"total": 25, "page": 2, "page_size": 10, "total_pages": 3}

    def test_exact_multiple_pages(self):
        body = _body(ApiResponse.paginated(data=[], total=20, page_size=10))
        assert body["pagination"]["total_pages"] == 2


class TestValidateRequest:
    def test_pass_when_all_present(self):
        assert validate_request({"a": 1, "b": 2}, ["a", "b"]) is None

    def test_missing_field(self):
        assert validate_request({"a": 1}, ["a", "b"]) == "缺少必需字段: b"

    def test_none_value_treated_as_missing(self):
        assert validate_request({"a": None}, ["a"]) == "缺少必需字段: a"


class TestSanitizeInput:
    def test_empty(self):
        assert sanitize_input("") == ""
        assert sanitize_input(None) == ""

    def test_strips_whitespace(self):
        assert sanitize_input("  hello \n ") == "hello"

    def test_truncates_over_max_length(self):
        assert len(sanitize_input("x" * 20, max_length=5)) == 5

    def test_under_limit_untouched(self):
        assert sanitize_input("abc") == "abc"
