"""app/services/base.py 服务基类确定性单测。"""

import pytest

from app.services.base import BaseService, handle_errors, retry


class TestHandleErrors:
    def test_success(self):
        @handle_errors(default_return="default")
        def add(a, b):
            return a + b

        assert add(1, 2) == 3

    def test_reraise_true_by_default(self):
        @handle_errors()
        def boom():
            raise ValueError("bad")

        with pytest.raises(ValueError):
            boom()

    def test_return_default_when_not_reraise(self):
        @handle_errors(default_return="fallback", reraise=False)
        def boom():
            raise RuntimeError("bad")

        assert boom() == "fallback"

    def test_custom_log_level(self, monkeypatch):
        from app.services import base as base_module

        log_calls = []

        class _Logger:
            @staticmethod
            def warning(msg):
                log_calls.append(msg)

            def error(self, msg):
                pass

        monkeypatch.setattr(base_module, "logger", _Logger())

        @handle_errors(default_return=None, reraise=False, log_level="warning")
        def boom():
            raise ValueError("x")

        assert boom() is None
        assert any("boom 执行失败" in c for c in log_calls)


class TestRetry:
    def test_success_first_try(self, monkeypatch):
        sleep_calls = []
        monkeypatch.setattr("app.services.base.time.sleep", sleep_calls.append)

        calls = 0

        @retry(max_retries=3, delay=0.01)
        def flaky():
            nonlocal calls
            calls += 1
            return "ok"

        assert flaky() == "ok"
        assert calls == 1
        assert sleep_calls == []

    def test_success_after_retries(self, monkeypatch):
        sleep_calls = []
        monkeypatch.setattr("app.services.base.time.sleep", sleep_calls.append)

        calls = 0

        @retry(max_retries=3, delay=0.01, backoff=2.0)
        def flaky():
            nonlocal calls
            calls += 1
            if calls < 3:
                raise ValueError("retry me")
            return "ok"

        assert flaky() == "ok"
        assert calls == 3
        assert sleep_calls == [0.01, 0.02]  # 延迟逐次翻倍

    def test_exhausted_raises_last_exception(self, monkeypatch):
        monkeypatch.setattr("app.services.base.time.sleep", lambda s: None)

        @retry(max_retries=2, delay=0.01)
        def always_fail():
            raise KeyError("boom")

        with pytest.raises(KeyError):
            always_fail()

    def test_exception_type_filtered(self, monkeypatch):
        """不在 exceptions 元组内的异常不重试、立即抛出。"""
        monkeypatch.setattr("app.services.base.time.sleep", lambda s: None)
        calls = 0

        @retry(max_retries=3, delay=0.01, exceptions=(ValueError,))
        def typed_fail():
            nonlocal calls
            calls += 1
            raise TypeError("not retried")

        with pytest.raises(TypeError):
            typed_fail()
        assert calls == 1


class TestBaseService:
    def test_init_logger(self):
        svc = BaseService()
        assert svc.logger is not None

    def test_handle_error_logs(self, monkeypatch):
        svc = BaseService()
        log_calls = []

        class _Logger:
            def error(self, msg, exc_info=False):
                log_calls.append((msg, exc_info))

        monkeypatch.setattr(svc, "logger", _Logger())
        svc._handle_error(ValueError("oops"), "上传")
        assert log_calls == [("上传: oops", True)]

    def test_safe_execute_success(self):
        svc = BaseService()
        assert svc._safe_execute(lambda a, b: a * b, 3, 4) == 12

    def test_safe_execute_fallback_default(self, monkeypatch):
        svc = BaseService()

        class _Logger:
            def error(self, msg, exc_info=False):
                pass

        monkeypatch.setattr(svc, "logger", _Logger())

        def boom():
            raise ValueError("bad")

        assert svc._safe_execute(boom, default="fallback") == "fallback"
