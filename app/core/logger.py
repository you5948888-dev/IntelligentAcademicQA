"""日志工厂模块。

提供统一的日志管理功能：
- 结构化日志（JSON格式）
- 分级日志（DEBUG/INFO/WARNING/ERROR）
- 日志轮转（按大小/时间）
- 多输出（控制台、文件）
- 请求追踪ID
"""

import json
import logging
import logging.handlers
import re
import sys
import uuid
from datetime import datetime
from pathlib import Path

# 敏感字段脱敏规则：匹配常见赋值形式（password=xxx / key : "xxx" 等）
_SENSITIVE_PATTERNS = [
    (re.compile(r"(password\s*[=:]\s*)[^\s,;&'\"]+", re.I), r"\1***"),
    (re.compile(r"(passwd\s*[=:]\s*)[^\s,;&'\"]+", re.I), r"\1***"),
    (re.compile(r"(api[_-]?key\s*[=:]\s*)[^\s,;&'\"]+", re.I), r"\1***"),
    (re.compile(r"(client[_-]?secret\s*[=:]\s*)[^\s,;&'\"]+", re.I), r"\1***"),
    (re.compile(r"(secret\s*[=:]\s*)[^\s,;&'\"]+", re.I), r"\1***"),
    (re.compile(r"(token\s*[=:]\s*)[^\s,;&'\"]+", re.I), r"\1***"),
    (re.compile(r"(authorization[:=]\s*bearer\s+)\S+", re.I), r"\1***"),
    (re.compile(r"(access[_-]?token['\"]?\s*[:=]\s*['\"]?)[^'\",\s}]+", re.I), r"\1***"),
    (
        re.compile(
            r"([\"'](?:password|api[_-]?key|secret|token|authorization)[\"']\s*[:=]\s*['\"]?)[^'\",\s}]+",
            re.I,
        ),
        r"\1***",
    ),
]


class SensitiveDataFilter(logging.Filter):
    """日志脱敏过滤器。

    在记录输出前将密码、Token、API Key、密钥、Bearer凭证等敏感值替换为 ***，
    避免敏感信息泄露到日志。
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = self._redact(record.msg)

        if record.args:
            new_args = [self._redact(arg) if isinstance(arg, str) else arg for arg in record.args]
            record.args = tuple(new_args)

        return True

    @staticmethod
    def _redact(text: str) -> str:
        for pattern, replacement in _SENSITIVE_PATTERNS:
            text = pattern.sub(replacement, text)
        return text


class StructuredFormatter(logging.Formatter):
    """结构化日志格式化器（JSON格式）。"""

    def format(self, record: logging.LogRecord) -> str:
        """将日志记录格式化为JSON。"""
        log_data = {
            "timestamp": datetime.fromtimestamp(record.created).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }

        # 添加请求追踪ID（如果存在）
        if hasattr(record, "request_id"):
            log_data["request_id"] = record.request_id

        # 添加异常信息
        if record.exc_info and record.exc_info[1]:
            log_data["exception"] = {
                "type": record.exc_info[0].__name__,
                "message": str(record.exc_info[1]),
                "traceback": self.formatException(record.exc_info),
            }

        # 添加额外字段
        if hasattr(record, "extra_data"):
            log_data["extra"] = record.extra_data

        return json.dumps(log_data, ensure_ascii=False)


class LoggerFactory:
    """日志工厂类。

    使用示例：
        # 获取logger
        logger = LoggerFactory.get_logger("my_module")

        # 使用request_id记录日志
        logger.info("处理请求", extra={"request_id": "req-123"})

        # 记录异常
        try:
            1 / 0
        except Exception as e:
            logger.error("发生错误", exc_info=True)
    """

    _loggers: dict[str, logging.Logger] = {}
    _initialized: bool = False
    _log_dir: Path = Path("logs")
    _log_level: str = "INFO"

    @classmethod
    def initialize(
        cls,
        log_dir: str = "logs",
        log_level: str = "INFO",
        enable_console: bool = True,
        enable_file: bool = True,
        enable_json: bool = False,
        max_bytes: int = 10 * 1024 * 1024,  # 10MB
        backup_count: int = 5,
    ) -> None:
        """初始化日志工厂。

        Args:
            log_dir: 日志文件目录
            log_level: 日志级别
            enable_console: 是否输出到控制台
            enable_file: 是否输出到文件
            enable_json: 是否使用JSON格式
            max_bytes: 单个日志文件最大大小
            backup_count: 保留的备份文件数量
        """
        if cls._initialized:
            return

        cls._log_dir = Path(log_dir)
        cls._log_level = log_level.upper()
        cls._log_dir.mkdir(parents=True, exist_ok=True)

        # 配置根logger
        root_logger = logging.getLogger()
        root_logger.setLevel(getattr(logging, cls._log_level))

        # 清除现有的处理器
        root_logger.handlers.clear()

        # 挂载脱敏过滤器：所有输出前屏蔽敏感信息（密码/Token/API Key/密钥）
        root_logger.addFilter(SensitiveDataFilter())

        # 控制台处理器
        if enable_console:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(getattr(logging, cls._log_level))
            if enable_json:
                console_handler.setFormatter(StructuredFormatter())
            else:
                console_formatter = logging.Formatter(
                    "%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
                )
                console_handler.setFormatter(console_formatter)
            root_logger.addHandler(console_handler)

        # 文件处理器（按大小轮转）
        if enable_file:
            file_handler = logging.handlers.RotatingFileHandler(
                cls._log_dir / "app.log",
                maxBytes=max_bytes,
                backupCount=backup_count,
                encoding="utf-8",
            )
            file_handler.setLevel(getattr(logging, cls._log_level))
            if enable_json:
                file_handler.setFormatter(StructuredFormatter())
            else:
                file_formatter = logging.Formatter(
                    "%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
                )
                file_handler.setFormatter(file_formatter)
            root_logger.addHandler(file_handler)

            # 错误日志单独文件
            error_handler = logging.handlers.RotatingFileHandler(
                cls._log_dir / "error.log",
                maxBytes=max_bytes,
                backupCount=backup_count,
                encoding="utf-8",
            )
            error_handler.setLevel(logging.ERROR)
            if enable_json:
                error_handler.setFormatter(StructuredFormatter())
            else:
                error_handler.setFormatter(file_formatter)
            root_logger.addHandler(error_handler)

        cls._initialized = True

    @classmethod
    def get_logger(cls, name: str) -> logging.Logger:
        """获取logger实例。

        Args:
            name: logger名称，通常使用模块名

        Returns:
            logging.Logger实例
        """
        if name not in cls._loggers:
            logger = logging.getLogger(name)
            cls._loggers[name] = logger

        return cls._loggers[name]

    @classmethod
    def generate_request_id(cls) -> str:
        """生成请求追踪ID。"""
        return str(uuid.uuid4())[:8]


# 便捷函数
def get_logger(name: str) -> logging.Logger:
    """获取logger的便捷函数。"""
    return LoggerFactory.get_logger(name)
