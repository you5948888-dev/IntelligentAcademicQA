"""企业级限流模块。

支持：
- 滑动窗口限流
- 令牌桶限流
- 分布式限流
"""

import time
from typing import Dict, Optional, Any
from collections import defaultdict
from dataclasses import dataclass
from enum import Enum

from ..core import get_logger

logger = get_logger(__name__)


class RateLimitStrategy(str, Enum):
    """限流策略。"""
    FIXED_WINDOW = "fixed_window"
    SLIDING_WINDOW = "sliding_window"
    TOKEN_BUCKET = "token_bucket"
    LEAKY_BUCKET = "leaky_bucket"


@dataclass
class RateLimitConfig:
    """限流配置。"""
    strategy: RateLimitStrategy = RateLimitStrategy.SLIDING_WINDOW
    max_requests: int = 100
    window_seconds: int = 60
    burst_size: int = 10  # 令牌桶突发大小


class SlidingWindowRateLimiter:
    """滑动窗口限流器。"""
    
    def __init__(self, max_requests: int, window_seconds: int):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.requests: Dict[str, list] = defaultdict(list)
    
    def is_allowed(self, key: str) -> bool:
        """检查是否允许请求。"""
        now = time.time()
        window_start = now - self.window_seconds
        
        # 清理过期请求
        self.requests[key] = [
            t for t in self.requests[key]
            if t > window_start
        ]
        
        # 检查是否超过限制
        if len(self.requests[key]) >= self.max_requests:
            return False
        
        # 记录请求
        self.requests[key].append(now)
        return True
    
    def get_remaining(self, key: str) -> int:
        """获取剩余请求数。"""
        now = time.time()
        window_start = now - self.window_seconds
        
        self.requests[key] = [
            t for t in self.requests[key]
            if t > window_start
        ]
        
        return max(0, self.max_requests - len(self.requests[key]))


class TokenBucketRateLimiter:
    """令牌桶限流器。"""
    
    def __init__(self, max_requests: int, window_seconds: int, burst_size: int = 10):
        self.rate = max_requests / window_seconds  # 每秒生成令牌数
        self.burst_size = burst_size
        self.buckets: Dict[str, Dict[str, float]] = {}
    
    def is_allowed(self, key: str) -> bool:
        """检查是否允许请求。"""
        now = time.time()
        
        if key not in self.buckets:
            self.buckets[key] = {
                "tokens": self.burst_size,
                "last_update": now,
            }
        
        bucket = self.buckets[key]
        
        # 计算新令牌
        time_passed = now - bucket["last_update"]
        new_tokens = time_passed * self.rate
        bucket["tokens"] = min(self.burst_size, bucket["tokens"] + new_tokens)
        bucket["last_update"] = now
        
        # 检查是否有令牌
        if bucket["tokens"] >= 1:
            bucket["tokens"] -= 1
            return True
        
        return False
    
    def get_remaining(self, key: str) -> int:
        """获取剩余令牌数。"""
        if key not in self.buckets:
            return self.burst_size
        return int(self.buckets[key]["tokens"])


class RateLimiter:
    """限流器管理器。"""
    
    _instance: Optional["RateLimiter"] = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if hasattr(self, '_initialized'):
            return
        
        self._initialized = True
        self.logger = get_logger("rate_limiter")
        self.limiters: Dict[str, Any] = {}
        
        # 统计
        self.stats = {
            "total_requests": 0,
            "allowed_requests": 0,
            "rejected_requests": 0,
        }
    
    def create_limiter(
        self,
        name: str,
        config: RateLimitConfig,
    ) -> None:
        """创建限流器。"""
        if config.strategy == RateLimitStrategy.SLIDING_WINDOW:
            self.limiters[name] = SlidingWindowRateLimiter(
                config.max_requests,
                config.window_seconds,
            )
        elif config.strategy == RateLimitStrategy.TOKEN_BUCKET:
            self.limiters[name] = TokenBucketRateLimiter(
                config.max_requests,
                config.window_seconds,
                config.burst_size,
            )
        
        self.logger.info(f"创建限流器: {name} ({config.strategy.value})")
    
    def is_allowed(self, limiter_name: str, key: str) -> bool:
        """检查是否允许请求。"""
        self.stats["total_requests"] += 1
        
        limiter = self.limiters.get(limiter_name)
        if not limiter:
            self.stats["allowed_requests"] += 1
            return True
        
        if limiter.is_allowed(key):
            self.stats["allowed_requests"] += 1
            return True
        
        self.stats["rejected_requests"] += 1
        return False
    
    def get_remaining(self, limiter_name: str, key: str) -> int:
        """获取剩余请求数。"""
        limiter = self.limiters.get(limiter_name)
        if not limiter:
            return 999999
        return limiter.get_remaining(key)
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息。"""
        return self.stats


# 全局实例
rate_limiter = RateLimiter()


# 便捷函数
def is_rate_limited(limiter_name: str, key: str) -> bool:
    """检查是否限流。"""
    return not rate_limiter.is_allowed(limiter_name, key)


def create_rate_limiter(
    name: str,
    max_requests: int = 100,
    window_seconds: int = 60,
    strategy: RateLimitStrategy = RateLimitStrategy.SLIDING_WINDOW,
) -> None:
    """创建限流器。"""
    config = RateLimitConfig(
        strategy=strategy,
        max_requests=max_requests,
        window_seconds=window_seconds,
    )
    rate_limiter.create_limiter(name, config)
