"""企业级熔断器模块。

支持：
- 熔断保护
- 降级策略
- 自动恢复
"""

import time
from typing import Callable, Any, Optional
from enum import Enum
from dataclasses import dataclass
from functools import wraps

from ..core import get_logger

logger = get_logger(__name__)


class CircuitState(str, Enum):
    """熔断器状态。"""
    CLOSED = "closed"        # 正常状态
    OPEN = "open"            # 熔断状态
    HALF_OPEN = "half_open"  # 半开状态


@dataclass
class CircuitBreakerConfig:
    """熔断器配置。"""
    failure_threshold: int = 5        # 失败阈值
    success_threshold: int = 3        # 成功阈值（半开状态）
    timeout: float = 60.0             # 熔断超时（秒）
    half_open_max_calls: int = 3      # 半开状态最大调用数


class CircuitBreaker:
    """熔断器。"""
    
    def __init__(
        self,
        name: str,
        config: CircuitBreakerConfig = None,
    ):
        self.name = name
        self.config = config or CircuitBreakerConfig()
        self.logger = get_logger(f"circuit.{name}")
        
        # 状态
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.success_count = 0
        self.last_failure_time = 0
        self.half_open_calls = 0
        
        # 统计
        self.stats = {
            "total_calls": 0,
            "successful_calls": 0,
            "failed_calls": 0,
            "rejected_calls": 0,
            "state_changes": 0,
        }
    
    def call(self, func: Callable, *args, **kwargs) -> Any:
        """执行调用。"""
        self.stats["total_calls"] += 1
        
        # 检查是否可以调用
        if not self._can_call():
            self.stats["rejected_calls"] += 1
            raise CircuitBreakerOpenError(f"熔断器 {self.name} 已打开")
        
        try:
            result = func(*args, **kwargs)
            self._on_success()
            return result
        except Exception as e:
            self._on_failure()
            raise
    
    def _can_call(self) -> bool:
        """检查是否可以调用。"""
        if self.state == CircuitState.CLOSED:
            return True
        
        if self.state == CircuitState.OPEN:
            # 检查是否超时
            if time.time() - self.last_failure_time > self.config.timeout:
                self._change_state(CircuitState.HALF_OPEN)
                return True
            return False
        
        if self.state == CircuitState.HALF_OPEN:
            # 半开状态限制调用数
            if self.half_open_calls < self.config.half_open_max_calls:
                self.half_open_calls += 1
                return True
            return False
        
        return False
    
    def _on_success(self) -> None:
        """成功回调。"""
        self.stats["successful_calls"] += 1
        
        if self.state == CircuitState.HALF_OPEN:
            self.success_count += 1
            if self.success_count >= self.config.success_threshold:
                self._change_state(CircuitState.CLOSED)
        
        # 重置失败计数
        if self.state == CircuitState.CLOSED:
            self.failure_count = 0
    
    def _on_failure(self) -> None:
        """失败回调。"""
        self.stats["failed_calls"] += 1
        self.failure_count += 1
        self.last_failure_time = time.time()
        
        if self.state == CircuitState.CLOSED:
            if self.failure_count >= self.config.failure_threshold:
                self._change_state(CircuitState.OPEN)
        
        if self.state == CircuitState.HALF_OPEN:
            self._change_state(CircuitState.OPEN)
    
    def _change_state(self, new_state: CircuitState) -> None:
        """改变状态。"""
        old_state = self.state
        self.state = new_state
        self.stats["state_changes"] += 1
        
        # 重置计数
        if new_state == CircuitState.CLOSED:
            self.failure_count = 0
            self.success_count = 0
        elif new_state == CircuitState.HALF_OPEN:
            self.success_count = 0
            self.half_open_calls = 0
        
        self.logger.info(f"状态变更: {old_state.value} -> {new_state.value}")
    
    def reset(self) -> None:
        """重置熔断器。"""
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.success_count = 0
        self.half_open_calls = 0
        self.logger.info("熔断器重置")
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息。"""
        return {
            "name": self.name,
            "state": self.state.value,
            **self.stats,
        }


class CircuitBreakerOpenError(Exception):
    """熔断器打开异常。"""
    pass


# 熔断器管理器
class CircuitBreakerManager:
    """熔断器管理器。"""
    
    _instance: Optional["CircuitBreakerManager"] = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if hasattr(self, '_initialized'):
            return
        
        self._initialized = True
        self.breakers: Dict[str, CircuitBreaker] = {}
    
    def get_or_create(
        self,
        name: str,
        config: CircuitBreakerConfig = None,
    ) -> CircuitBreaker:
        """获取或创建熔断器。"""
        if name not in self.breakers:
            self.breakers[name] = CircuitBreaker(name, config)
        return self.breakers[name]
    
    def get_all_stats(self) -> Dict[str, Any]:
        """获取所有熔断器统计。"""
        return {
            name: breaker.get_stats()
            for name, breaker in self.breakers.items()
        }


# 全局实例
circuit_manager = CircuitBreakerManager()


# 装饰器
def circuit_breaker(
    name: str,
    failure_threshold: int = 5,
    timeout: float = 60.0,
):
    """熔断器装饰器。"""
    def decorator(func):
        breaker = circuit_manager.get_or_create(
            name,
            CircuitBreakerConfig(
                failure_threshold=failure_threshold,
                timeout=timeout,
            ),
        )
        
        @wraps(func)
        def wrapper(*args, **kwargs):
            return breaker.call(func, *args, **kwargs)
        
        wrapper.breaker = breaker
        return wrapper
    return decorator
