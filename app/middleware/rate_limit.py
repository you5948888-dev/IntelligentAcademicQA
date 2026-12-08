"""限流中间件。

提供API限流功能：
- 基于IP的限流
- 基于用户的限流
- 可配置的限流策略
"""

import time
from collections import defaultdict
from typing import Dict, Tuple

from fastapi import Request, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from ..core import get_config, get_logger

logger = get_logger(__name__)


class RateLimitStore:
    """限流存储。"""

    def __init__(self):
        """初始化限流存储。"""
        self._requests: Dict[str, list] = defaultdict(list)

    def is_allowed(
        self, key: str, max_requests: int, window_seconds: int
    ) -> Tuple[bool, Dict[str, int]]:
        """检查是否允许请求。

        Args:
            key: 限流键（如IP地址）
            max_requests: 窗口内最大请求数
            window_seconds: 时间窗口（秒）

        Returns:
            (是否允许, 限流信息)
        """
        now = time.time()
        window_start = now - window_seconds

        # 清理过期记录
        self._requests[key] = [
            req_time for req_time in self._requests[key] if req_time > window_start
        ]

        # 检查是否超过限制
        current_count = len(self._requests[key])

        if current_count >= max_requests:
            # 计算需要等待的时间
            oldest_request = self._requests[key][0]
            retry_after = int(oldest_request + window_seconds - now) + 1

            return False, {
                "limit": max_requests,
                "remaining": 0,
                "reset": retry_after,
            }

        # 记录请求
        self._requests[key].append(now)

        return True, {
            "limit": max_requests,
            "remaining": max_requests - current_count - 1,
            "reset": window_seconds,
        }

    def cleanup(self, max_age: int = 3600) -> None:
        """清理过期记录。

        Args:
            max_age: 最大保留时间（秒）
        """
        now = time.time()
        keys_to_delete = []

        for key, requests in self._requests.items():
            # 清理过期记录
            self._requests[key] = [req_time for req_time in requests if req_time > now - max_age]

            # 如果为空，标记删除
            if not self._requests[key]:
                keys_to_delete.append(key)

        for key in keys_to_delete:
            del self._requests[key]


class RateLimitMiddleware(BaseHTTPMiddleware):
    """限流中间件。"""

    def __init__(self, app, config: dict = None):
        """初始化限流中间件。

        Args:
            app: FastAPI应用
            config: 限流配置
        """
        super().__init__(app)

        config = config or get_config("rate_limit", {})

        self.enabled = config.get("enabled", True)
        self.default_limit = config.get("default_limit", 100)
        self.default_window = config.get("default_window", 60)

        # 路径特定限流
        self.path_limits = config.get(
            "path_limits",
            {
                "/api/auth/login": {"limit": 5, "window": 60},
                "/api/auth/register": {"limit": 3, "window": 60},
                "/chat/stream": {"limit": 20, "window": 60},
            },
        )

        self.store = RateLimitStore()

    async def dispatch(self, request: Request, call_next):
        """处理请求。"""
        if not self.enabled:
            return await call_next(request)

        # 获取限流键：按「来源 + 路径」分桶。若只按来源聚合，页面/接口的正常浏览
        # 请求会共同消耗单一路径的配额，导致首次提问就命中 /chat/stream 的 429。
        path = request.url.path
        key = f"{self._get_rate_limit_key(request)}:{path}"
        limit_config = self.path_limits.get(
            path,
            {
                "limit": self.default_limit,
                "window": self.default_window,
            },
        )

        # 检查是否允许
        allowed, info = self.store.is_allowed(
            key=key,
            max_requests=limit_config["limit"],
            window_seconds=limit_config["window"],
        )

        if not allowed:
            logger.warning(f"限流触发: {key}, path={path}")
            # 直接返回 429 响应：在 BaseHTTPMiddleware.dispatch 内抛 HTTPException 会逃逸到
            # ServerErrorMiddleware 变成 500 并丢失限流响应头，因此改为显式构造回复。
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={"status": "error", "message": "请求过于频繁，请稍后重试"},
                headers={
                    "X-RateLimit-Limit": str(info["limit"]),
                    "X-RateLimit-Remaining": str(info["remaining"]),
                    "X-RateLimit-Reset": str(info["reset"]),
                    "Retry-After": str(info["reset"]),
                },
            )

        # 处理请求
        response = await call_next(request)

        # 添加限流响应头
        response.headers["X-RateLimit-Limit"] = str(info["limit"])
        response.headers["X-RateLimit-Remaining"] = str(info["remaining"])
        response.headers["X-RateLimit-Reset"] = str(info["reset"])

        return response

    def _get_rate_limit_key(self, request: Request) -> str:
        """获取限流键。

        优先使用用户ID，否则使用IP地址。
        """
        # 尝试从认证信息获取用户ID
        auth = request.headers.get("Authorization", "")
        if auth.startswith("Bearer "):
            # 这里简化处理，实际应该解析Token
            return f"user:{auth[7:20]}"

        # 使用IP地址
        forwarded = request.headers.get("X-Forwarded-For")
        if forwarded:
            ip = forwarded.split(",")[0].strip()
        else:
            ip = request.client.host if request.client else "unknown"

        return f"ip:{ip}"


def register_rate_limit(app, config: dict = None) -> None:
    """注册限流中间件。

    Args:
        app: FastAPI应用
        config: 限流配置
    """
    app.add_middleware(RateLimitMiddleware, config=config)
    logger.info("限流中间件已注册")
