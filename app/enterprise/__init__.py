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

from .database import DatabaseManager, db_manager, get_write_session, get_read_session
from .cache import RedisManager, redis_manager, cached
from .message_queue import MessageQueue, message_queue, publish_event, publish_task, subscribe
from .rbac import RBACManager, rbac_manager, Permission, check_permission, assign_role
from .audit import AuditLogger, audit_logger, AuditAction, AuditLevel, log_audit
from .circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerConfig,
    CircuitBreakerManager,
    circuit_manager,
    circuit_breaker,
    CircuitBreakerOpenError,
)
from .rate_limiter import (
    RateLimiter,
    RateLimitConfig,
    RateLimitStrategy,
    rate_limiter,
    is_rate_limited,
    create_rate_limiter,
)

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
