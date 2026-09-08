"""核心模块。

提供工程规范的基础组件：
- 日志工厂（LoggerFactory）
- 异常工厂（ExceptionFactory）
- 配置工厂（ConfigFactory）
- 数据库工厂（DatabaseFactory）
- LLM工厂（LLMFactory）
- 缓存工厂（CacheFactory）
- 认证服务（AuthService）
"""

# 注意：logger 必须最先导入，llm_factory/其他子模块可能引用 get_logger。
# isort 请勿重排本文件的导入顺序（见 pyproject per-file-ignores）。
from .logger import LoggerFactory, get_logger  # isort:skip
from .config import ConfigFactory, get_config, get_config_section  # isort:skip
from .database import Base, DatabaseFactory, get_db_session, init_database  # isort:skip
from .exceptions import (  # isort:skip
    BaseException,
    BusinessException,
    NotFoundException,
    UnauthorizedException,
    ForbiddenException,
    RateLimitException,
    ValidationException,
    LLMException,
    RetrievalException,
    DatabaseException,
    ExceptionFactory,
    ErrorCode,
)
from .llm_factory import BaseLLM, LLMFactory, LLMProvider, get_llm  # isort:skip

__all__ = [
    # 日志
    "LoggerFactory",
    "get_logger",
    # 异常
    "BaseException",
    "BusinessException",
    "NotFoundException",
    "UnauthorizedException",
    "ForbiddenException",
    "RateLimitException",
    "ValidationException",
    "LLMException",
    "RetrievalException",
    "DatabaseException",
    "ExceptionFactory",
    "ErrorCode",
    # 配置
    "ConfigFactory",
    "get_config",
    "get_config_section",
    # 数据库
    "DatabaseFactory",
    "get_db_session",
    "init_database",
    "Base",
    # LLM
    "LLMFactory",
    "get_llm",
    "BaseLLM",
    "LLMProvider",
]
