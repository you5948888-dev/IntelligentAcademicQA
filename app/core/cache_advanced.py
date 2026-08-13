"""缓存优化模块。

提供高级缓存功能：
- 分层缓存
- 缓存预热
- 缓存统计
"""

import time
import hashlib
import json
from typing import Any, Optional, Dict, List, Callable
from functools import wraps
from collections import OrderedDict

from ..core import get_logger

logger = get_logger(__name__)


class LRUCache:
    """LRU缓存。"""
    
    def __init__(self, capacity: int = 1000):
        """初始化LRU缓存。
        
        Args:
            capacity: 缓存容量
        """
        self.capacity = capacity
        self.cache: OrderedDict = OrderedDict()
        self.hits = 0
        self.misses = 0
    
    def get(self, key: str) -> Optional[Any]:
        """获取缓存。"""
        if key in self.cache:
            # 移到最后（最近使用）
            self.cache.move_to_end(key)
            self.hits += 1
            return self.cache[key]
        
        self.misses += 1
        return None
    
    def put(self, key: str, value: Any) -> None:
        """设置缓存。"""
        if key in self.cache:
            self.cache.move_to_end(key)
        self.cache[key] = value
        
        # 超出容量，删除最旧的
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
    
    def delete(self, key: str) -> bool:
        """删除缓存。"""
        if key in self.cache:
            del self.cache[key]
            return True
        return False
    
    def clear(self) -> None:
        """清空缓存。"""
        self.cache.clear()
        self.hits = 0
        self.misses = 0
    
    @property
    def hit_rate(self) -> float:
        """命中率。"""
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计。"""
        return {
            "size": len(self.cache),
            "capacity": self.capacity,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hit_rate, 4),
        }


class TieredCache:
    """分层缓存。
    
    L1: 内存LRU缓存（快速）
    L2: Redis缓存（可选）
    """
    
    def __init__(
        self,
        l1_capacity: int = 1000,
        redis_url: Optional[str] = None,
    ):
        """初始化分层缓存。
        
        Args:
            l1_capacity: L1缓存容量
            redis_url: Redis连接URL
        """
        self.l1 = LRUCache(l1_capacity)
        self.l2 = None
        
        if redis_url:
            try:
                import redis
                self.l2 = redis.from_url(redis_url, decode_responses=True)
                logger.info("Redis缓存初始化成功")
            except Exception as e:
                logger.warning(f"Redis初始化失败: {e}")
        
        self.logger = get_logger("cache.tiered")
    
    def get(self, key: str) -> Optional[Any]:
        """获取缓存。"""
        # L1查找
        value = self.l1.get(key)
        if value is not None:
            return value
        
        # L2查找
        if self.l2:
            try:
                value = self.l2.get(key)
                if value is not None:
                    # 反序列化
                    deserialized = json.loads(value)
                    # 回填L1
                    self.l1.put(key, deserialized)
                    return deserialized
            except Exception as e:
                self.logger.error(f"L2缓存读取失败: {e}")
        
        return None
    
    def put(self, key: str, value: Any, ttl: int = 300) -> None:
        """设置缓存。
        
        Args:
            key: 缓存键
            value: 缓存值
            ttl: 过期时间（秒）
        """
        # L1写入
        self.l1.put(key, value)
        
        # L2写入
        if self.l2:
            try:
                serialized = json.dumps(value, ensure_ascii=False)
                self.l2.setex(key, ttl, serialized)
            except Exception as e:
                self.logger.error(f"L2缓存写入失败: {e}")
    
    def delete(self, key: str) -> None:
        """删除缓存。"""
        self.l1.delete(key)
        if self.l2:
            try:
                self.l2.delete(key)
            except Exception as e:
                self.logger.error(f"L2缓存删除失败: {e}")
    
    def clear(self) -> None:
        """清空缓存。"""
        self.l1.clear()
        if self.l2:
            try:
                self.l2.flushdb()
            except Exception as e:
                self.logger.error(f"L2缓存清空失败: {e}")
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计。"""
        stats = {
            "l1": self.l1.get_stats(),
            "l2_enabled": self.l2 is not None,
        }
        
        if self.l2:
            try:
                info = self.l2.info()
                stats["l2"] = {
                    "keys": self.l2.dbsize(),
                    "memory_used": info.get("used_memory_human", "N/A"),
                }
            except Exception:
                stats["l2"] = {"error": "无法获取"}
        
        return stats


def cache_key(*args, **kwargs) -> str:
    """生成缓存键。"""
    key_parts = [str(arg) for arg in args]
    key_parts.extend([f"{k}={v}" for k, v in sorted(kwargs.items())])
    key_str = ":".join(key_parts)
    return hashlib.md5(key_str.encode()).hexdigest()


def cached(
    cache: TieredCache,
    ttl: int = 300,
    key_prefix: str = "",
):
    """缓存装饰器。
    
    使用示例：
        cache = TieredCache()
        
        @cached(cache, ttl=60)
        def get_user(user_id):
            return db.query(user_id)
    """
    def decorator(func: Callable):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # 生成缓存键
            key = f"{key_prefix}:{func.__name__}:{cache_key(*args, **kwargs)}"
            
            # 尝试从缓存获取
            result = cache.get(key)
            if result is not None:
                logger.debug(f"缓存命中: {key}")
                return result
            
            # 执行函数
            result = func(*args, **kwargs)
            
            # 存入缓存
            cache.put(key, result, ttl)
            logger.debug(f"缓存设置: {key}")
            
            return result
        
        return wrapper
    return decorator


# 全局缓存实例
_cache: Optional[TieredCache] = None


def get_tiered_cache(redis_url: Optional[str] = None) -> TieredCache:
    """获取分层缓存实例。"""
    global _cache
    if _cache is None:
        _cache = TieredCache(redis_url=redis_url)
    return _cache
