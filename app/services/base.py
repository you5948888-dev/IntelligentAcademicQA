"""服务基类。

提供统一的服务基础功能：
- 错误处理
- 日志记录
- 重试机制
"""

import time
import functools
from typing import Any, Callable, Optional, TypeVar, cast
from functools import wraps

from ..core import get_logger, ExceptionFactory

logger = get_logger(__name__)

F = TypeVar('F', bound=Callable[..., Any])


def handle_errors(
    default_return: Any = None,
    reraise: bool = True,
    log_level: str = "error",
):
    """错误处理装饰器
    
    Args:
        default_return: 出错时的默认返回值
        reraise: 是否重新抛出异常
        log_level: 日志级别
    """
    def decorator(func: F) -> F:
        @wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                log_func = getattr(logger, log_level, logger.error)
                log_func(f"{func.__name__} 执行失败: {e}")
                
                if reraise:
                    raise
                return default_return
        return wrapper
    return decorator


def retry(
    max_retries: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    exceptions: tuple = (Exception,),
):
    """重试装饰器
    
    Args:
        max_retries: 最大重试次数
        delay: 初始延迟（秒）
        backoff: 延迟倍数
        exceptions: 需要重试的异常类型
    """
    def decorator(func: F) -> F:
        @wraps(func)
        def wrapper(*args, **kwargs):
            current_delay = delay
            last_exception = None
            
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt < max_retries:
                        logger.warning(
                            f"{func.__name__} 第{attempt + 1}次失败，"
                            f"{current_delay:.1f}秒后重试: {e}"
                        )
                        time.sleep(current_delay)
                        current_delay *= backoff
            
            logger.error(f"{func.__name__} 重试{max_retries}次后仍然失败")
            raise last_exception
        return wrapper
    return decorator


class BaseService:
    """服务基类"""
    
    def __init__(self):
        self.logger = get_logger(self.__class__.__name__)
    
    def _handle_error(self, error: Exception, context: str = "") -> None:
        """统一错误处理"""
        error_msg = f"{context}: {error}" if context else str(error)
        self.logger.error(error_msg, exc_info=True)
    
    def _safe_execute(
        self,
        func: Callable,
        *args,
        default: Any = None,
        **kwargs,
    ) -> Any:
        """安全执行函数"""
        try:
            return func(*args, **kwargs)
        except Exception as e:
            self._handle_error(e, func.__name__)
            return default
