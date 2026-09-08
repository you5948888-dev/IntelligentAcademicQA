"""core/logger.py 日志工厂（脱敏、JSON格式化、初始化、缓存、request_id）确定性单测。"""

import json
import logging

import pytest

from app.core.logger import LoggerFactory, SensitiveDataFilter, StructuredFormatter, get_logger


@pytest.fixture
def isolate_logger(monkeypatch):
    """隔离 LoggerFactory 类级状态与根 logger 处理器。"""
    root = logging.getLogger()
    saved_handlers = list(root.handlers)
    saved_root_level = root.level
    root.handlers.clear()
    monkeypatch.setattr(LoggerFactory, "_initialized", False)
    monkeypatch.setattr(LoggerFactory, "_loggers", {})
    monkeypatch.setattr(LoggerFactory, "_log_dir", None)
    yield root
    root.handlers.clear()  # 关闭本测试创建的处理器
    root.handlers.extend(saved_handlers)
    root.setLevel(saved_root_level)
    for h in list(root.handlers):  # 关闭 RotatingFileHandler 释放文件句柄
        if hasattr(h, "close"):
            h.close()


def _make_record():
    logger = logging.getLogger("t")
    return logger.makeRecord("t", logging.INFO, "/x.py", 12, "", None, None)


class TestSensitiveDataFilter:
    def test_redacts_msg(self):
        f = SensitiveDataFilter()
        rec = _make_record()
        rec.msg = "login password=secret123 token=abc apikey=xyz"
        f.filter(rec)
        assert "secret123" not in rec.msg
        assert rec.msg.count("***") == 3

    def test_redacts_edge_cases(self):
        f = SensitiveDataFilter()
        rec = _make_record()
        rec.msg = "auth Authorization: Bearer eyJhbGciOiJIUzI1NiJ9xx client_secret=s3cr3t api_key=k"
        f.filter(rec)
        assert "eyJhbGciOiJIUzI1NiJ9xx" not in rec.msg
        assert "s3cr3t" not in rec.msg
        assert rec.msg.count("***") == 3

    def test_redacts_args(self):
        f = SensitiveDataFilter()
        rec = _make_record()
        rec.msg = "password=%s"
        rec.args = ("hunter2",)
        f.filter(rec)
        assert rec.msg == "password=***"
        assert rec.args == ("hunter2",)

    def test_non_string_args_untouched(self):
        f = SensitiveDataFilter()
        rec = _make_record()
        rec.msg = "count=%s"
        rec.args = (42,)
        f.filter(rec)
        assert rec.args == (42,)

    def test_plain_message_unchanged(self):
        f = SensitiveDataFilter()
        rec = _make_record()
        rec.msg = "hello world"
        f.filter(rec)
        assert rec.msg == "hello world"


class TestStructuredFormatter:
    def test_basic_json_fields(self):
        fmt = StructuredFormatter()
        rec = _make_record()
        rec.name = "my.module"
        rec.levelname = "INFO"
        rec.getMessage = lambda: "a message"
        out = json.loads(fmt.format(rec))
        assert out["logger"] == "my.module"
        assert out["level"] == "INFO"
        assert out["message"] == "a message"
        assert out["module"] == rec.module
        assert "timestamp" in out

    def test_request_id_included(self):
        fmt = StructuredFormatter()
        rec = _make_record()
        rec.getMessage = lambda: "m"
        rec.request_id = "req-123"
        out = json.loads(fmt.format(rec))
        assert out["request_id"] == "req-123"

    def test_extra_data_included(self):
        fmt = StructuredFormatter()
        rec = _make_record()
        rec.getMessage = lambda: "m"
        rec.extra_data = {"k": 1}
        out = json.loads(fmt.format(rec))
        assert out["extra"] == {"k": 1}

    def test_exception_included(self):
        fmt = StructuredFormatter()
        rec = _make_record()
        rec.getMessage = lambda: "boom"
        try:
            raise ValueError("bad")
        except ValueError:
            rec.exc_info = __import__("sys").exc_info()
        out = json.loads(fmt.format(rec))
        assert out["exception"]["type"] == "ValueError"
        assert out["exception"]["message"] == "bad"
        assert "Traceback" in out["exception"]["traceback"]


class TestLoggerFactory:
    def test_get_logger_caches(self, isolate_logger):
        a = LoggerFactory.get_logger("mod_a")
        b = LoggerFactory.get_logger("mod_a")
        assert a is b

    def test_get_logger_helper(self, isolate_logger):
        assert get_logger("mod_z") is LoggerFactory.get_logger("mod_z")

    def test_generate_request_id_length(self):
        assert len(LoggerFactory.generate_request_id()) == 8

    def test_initialize_creates_plain_file_handlers(self, isolate_logger, tmp_path):
        LoggerFactory.initialize(
            log_dir=str(tmp_path),
            log_level="DEBUG",
            enable_console=False,
            enable_json=False,
            max_bytes=1024,
            backup_count=2,
        )
        assert (tmp_path / "app.log").exists()
        assert (tmp_path / "error.log").exists()

    def test_initialize_json_sets_structured_formatter(self, isolate_logger, tmp_path):
        LoggerFactory.initialize(
            log_dir=str(tmp_path),
            log_level="INFO",
            enable_console=False,
            enable_json=True,
        )
        root = isolate_logger
        assert all(
            isinstance(h.formatter, StructuredFormatter)
            for h in root.handlers
            if getattr(h, "baseFilename", None)
        )

    def test_initialize_is_idempotent(self, isolate_logger, tmp_path):
        LoggerFactory.initialize(log_dir=str(tmp_path), log_level="INFO", enable_console=False)
        handler_count = len(isolate_logger.handlers)
        # 再次调用（_initialized 已为 True）不应重复清空/重挂处理器
        LoggerFactory.initialize(log_dir=str(tmp_path), log_level="INFO", enable_console=False)
        assert len(isolate_logger.handlers) == handler_count

    def test_initialize_plain_writes_to_file(self, isolate_logger, tmp_path):
        LoggerFactory.initialize(
            log_dir=str(tmp_path),
            log_level="INFO",
            enable_console=False,
            enable_json=False,
        )
        lg = LoggerFactory.get_logger("file_log")
        lg.info("hello-readable")
        assert "hello-readable" in (tmp_path / "app.log").read_text(encoding="utf-8")
