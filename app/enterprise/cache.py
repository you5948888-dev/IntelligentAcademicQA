"""企业级缓存模块。

支持：
- Redis集群
- 分布式锁
- 缓存预热
- 缓存降级
"""

import hashlib
import json
import time
from contextlib import contextmanager
from functools import wraps
from typing import Any, Callable, Dict, Optional

from ..core import get_logger

logger = get_logger(__name__)


class RedisManager:
    """Redis管理器。

    支持集群模式和哨兵模式。
    """

    _instance: Optional["RedisManager"] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if hasattr(self, "_initialized"):
            return

        self._initialized = True
        self.client = None
        self.logger = get_logger("redis")

        # 统计
        self.stats = {
            "hits": 0,
            "misses": 0,
            "sets": 0,
            "deletes": 0,
        }

    def initialize(
        self,
        url: str = "redis://localhost:6379/0",
        max_connections: int = 50,
        socket_timeout: int = 5,
        socket_connect_timeout: int = 5,
        retry_on_timeout: bool = True,
    ) -> None:
        """初始化Redis连接。"""
        try:
            import redis

            # 解析URL
            self.client = redis.from_url(
                url,
                max_connections=max_connections,
                socket_timeout=socket_timeout,
                socket_connect_timeout=socket_connect_timeout,
                retry_on_timeout=retry_on_timeout,
                decode_responses=True,
            )

            # 测试连接
            self.client.ping()
            self.logger.info(f"Redis连接成功: {url}")

        except ImportError:
            self.logger.warning("redis包未安装，使用内存缓存降级")
            self.client = MemoryCache()
        except Exception as e:
            self.logger.warning(f"Redis连接失败: {e}，使用内存缓存降级")
            self.client = MemoryCache()

    def get(self, key: str) -> Any | None:
        """获取缓存。"""
        try:
            value = self.client.get(key)
            if value is not None:
                self.stats["hits"] += 1
                return json.loads(value)
            self.stats["misses"] += 1
            return None
        except Exception as e:
            self.logger.error(f"Redis GET失败: {e}")
            self.stats["misses"] += 1
            return None

    def set(
        self,
        key: str,
        value: Any,
        ttl: int = 300,
    ) -> bool:
        """设置缓存。"""
        try:
            serialized = json.dumps(value, ensure_ascii=False)
            self.client.setex(key, ttl, serialized)
            self.stats["sets"] += 1
            return True
        except Exception as e:
            self.logger.error(f"Redis SET失败: {e}")
            return False

    def delete(self, key: str) -> bool:
        """删除缓存。"""
        try:
            self.client.delete(key)
            self.stats["deletes"] += 1
            return True
        except Exception as e:
            self.logger.error(f"Redis DELETE失败: {e}")
            return False

    def exists(self, key: str) -> bool:
        """检查缓存是否存在。"""
        try:
            return self.client.exists(key) > 0
        except Exception:
            return False

    def incr(self, key: str, amount: int = 1) -> int:
        """递增计数器。"""
        try:
            return self.client.incr(key, amount)
        except Exception as e:
            self.logger.error(f"Redis INCR失败: {e}")
            return 0

    def expire(self, key: str, ttl: int) -> bool:
        """设置过期时间。"""
        try:
            return self.client.expire(key, ttl)
        except Exception:
            return False

    @contextmanager
    def lock(
        self,
        key: str,
        timeout: int = 10,
        blocking_timeout: int = 5,
    ):
        """分布式锁。"""
        lock_key = f"lock:{key}"
        lock_value = str(time.time())

        acquired = False
        try:
            # 尝试获取锁
            start_time = time.time()
            while time.time() - start_time < blocking_timeout:
                if self.client.set(lock_key, lock_value, nx=True, ex=timeout):
                    acquired = True
                    break
                time.sleep(0.1)

            if not acquired:
                raise TimeoutError(f"获取锁超时: {key}")

            yield

        finally:
            if acquired:
                # 释放锁（Lua脚本保证原子性）
                lua_script = """
                if redis.call("get", KEYS[1]) == ARGV[1] then
                    return redis.call("del", KEYS[1])
                else
                    return 0
                end
                """
                try:
                    self.client.eval(lua_script, 1, lock_key, lock_value)
                except Exception:
                    pass

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息。"""
        total = self.stats["hits"] + self.stats["misses"]
        hit_rate = self.stats["hits"] / total if total > 0 else 0

        return {
            **self.stats,
            "hit_rate": round(hit_rate, 4),
        }

    def health_check(self) -> Dict[str, Any]:
        """健康检查。"""
        try:
            start = time.time()
            self.client.ping()
            latency = time.time() - start

            return {
                "status": "healthy",
                "latency_ms": round(latency * 1000, 2),
                "stats": self.get_stats(),
            }
        except Exception as e:
            return {
                "status": "unhealthy",
                "error": str(e),
            }

    def close(self) -> None:
        """关闭连接。"""
        if self.client and hasattr(self.client, "close"):
            self.client.close()
        self.logger.info("Redis连接已关闭")


class MemoryCache:
    """内存缓存（Redis降级方案）。"""

    def __init__(self, max_size: int = 10000):
        self.cache = {}
        self.expiry = {}
        self.max_size = max_size

    def get(self, key: str) -> str | None:
        if key in self.cache:
            if key in self.expiry and time.time() > self.expiry[key]:
                del self.cache[key]
                del self.expiry[key]
                return None
            return self.cache[key]
        return None

    def set(self, key: str, value: str, ex: int = None, nx: bool = False) -> bool:
        if nx and key in self.cache:
            return False

        if len(self.cache) >= self.max_size:
            # 删除最旧的
            oldest_key = next(iter(self.cache))
            del self.cache[oldest_key]
            self.expiry.pop(oldest_key, None)

        self.cache[key] = value
        if ex:
            self.expiry[key] = time.time() + ex
        return True

    def setex(self, name: str, time: int, value: str) -> bool:
        """兼容 Redis SETEX(name, time, value)：带过期时间写入。

        RedisManager 的写入路径统一走 `client.setex(key, ttl, serialized)`，
        因此必须遵循 Redis 的「name, time, value」实参顺序——否则过期时间会被
        当成 value 写入导致“内存降级”分支静默失败。这里复用到 set(key, value, ex)。
        """
        return self.set(name, value, ex=time)

    def delete(self, key: str) -> int:
        if key in self.cache:
            del self.cache[key]
            self.expiry.pop(key, None)
            return 1
        return 0

    def exists(self, key: str) -> bool:
        return self.get(key) is not None

    def incr(self, key: str, amount: int = 1) -> int:
        value = int(self.get(key) or "0") + amount
        self.set(key, str(value))
        return value

    def expire(self, key: str, ttl: int) -> bool:
        if key in self.cache:
            self.expiry[key] = time.time() + ttl
            return True
        return False

    def ping(self) -> bool:
        return True

    def close(self) -> None:
        self.cache.clear()
        self.expiry.clear()


# 全局实例
redis_manager = RedisManager()


def cached(
    key_prefix: str = "",
    ttl: int = 300,
):
    """缓存装饰器。"""

    def decorator(func: Callable):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # 生成缓存键
            cache_key = (
                f"{key_prefix}:{func.__name__}:{hashlib.md5(str(args).encode()).hexdigest()}"
            )

            # 尝试从缓存获取
            result = redis_manager.get(cache_key)
            if result is not None:
                return result

            # 执行函数
            result = func(*args, **kwargs)

            # 存入缓存
            redis_manager.set(cache_key, result, ttl)

            return result

        return wrapper

    return decorator
