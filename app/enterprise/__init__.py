"""企业级模块。

提供企业级功能：
- 数据库管理（读写分离）
- 缓存管理（Redis集群）
- 消息队列（异步任务）
- RBAC权限管理
- 审计日志
- 熔断器
- 限流器
"""

from .audit import AuditAction, AuditLevel, AuditLogger, audit_logger, log_audit
from .cache import RedisManager, cached, redis_manager
from .circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerConfig,
    CircuitBreakerManager,
    CircuitBreakerOpenError,
    circuit_breaker,
    circuit_manager,
)
from .database import DatabaseManager, db_manager, get_read_session, get_write_session
from .message_queue import MessageQueue, message_queue, publish_event, publish_task, subscribe
from .rate_limiter import (
    RateLimitConfig,
    RateLimiter,
    RateLimitStrategy,
    create_rate_limiter,
    is_rate_limited,
    rate_limiter,
)
from .rbac import Permission, RBACManager, assign_role, check_permission, rbac_manager

__all__ = [
    # 数据库
    "DatabaseManager",
    "db_manager",
    "get_write_session",
    "get_read_session",
    # 缓存
    "RedisManager",
    "redis_manager",
    "cached",
    # 消息队列
    "MessageQueue",
    "message_queue",
    "publish_event",
    "publish_task",
    "subscribe",
    # RBAC
    "RBACManager",
    "rbac_manager",
    "Permission",
    "check_permission",
    "assign_role",
    # 审计
    "AuditLogger",
    "audit_logger",
    "AuditAction",
    "AuditLevel",
    "log_audit",
    # 熔断器
    "CircuitBreaker",
    "CircuitBreakerConfig",
    "CircuitBreakerManager",
    "circuit_manager",
    "circuit_breaker",
    "CircuitBreakerOpenError",
    # 限流器
    "RateLimiter",
    "RateLimitConfig",
    "RateLimitStrategy",
    "rate_limiter",
    "is_rate_limited",
    "create_rate_limiter",
]
