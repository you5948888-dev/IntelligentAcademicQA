"""语义缓存模块。

基于语义相似度的缓存：
- 语义去重
- 相似问题缓存
- 智能失效
"""

import hashlib
import json
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from collections import OrderedDict

from ..core import get_logger

logger = get_logger(__name__)


@dataclass
class CacheEntry:
    """缓存条目。"""
    key: str
    query: str
    query_embedding: List[float]
    answer: str
    metadata: Dict[str, Any]
    hit_count: int = 0


class SemanticCache:
    """语义缓存。
    
    基于语义相似度的缓存，相似问题可以命中缓存。
    
    使用示例：
        cache = SemanticCache(similarity_threshold=0.85)
        
        # 设置缓存
        cache.set("人工智能学分要求", embedding, "160学分")
        
        # 获取缓存（相似问题也能命中）
        result = cache.get("人工智能专业毕业学分是多少", query_embedding)
    """
    
    def __init__(
        self,
        capacity: int = 1000,
        similarity_threshold: float = 0.85,
    ):
        """初始化语义缓存。
        
        Args:
            capacity: 缓存容量
            similarity_threshold: 相似度阈值
        """
        self.capacity = capacity
        self.similarity_threshold = similarity_threshold
        self.cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self.logger = get_logger("semantic_cache")
        
        # 统计
        self.hits = 0
        self.misses = 0
        self.semantic_hits = 0
    
    def get(
        self,
        query: str,
        query_embedding: List[float],
    ) -> Optional[Tuple[str, Dict[str, Any]]]:
        """获取缓存。
        
        Args:
            query: 查询文本
            query_embedding: 查询向量
            
        Returns:
            (答案, 元数据) 或 None
        """
        # 1. 精确匹配
        exact_key = self._hash_query(query)
        if exact_key in self.cache:
            entry = self.cache[exact_key]
            entry.hit_count += 1
            self.cache.move_to_end(exact_key)
            self.hits += 1
            self.logger.debug(f"精确命中: {query[:50]}...")
            return entry.answer, entry.metadata
        
        # 2. 语义匹配
        for key, entry in self.cache.items():
            similarity = self._cosine_similarity(query_embedding, entry.query_embedding)
            if similarity >= self.similarity_threshold:
                entry.hit_count += 1
                self.cache.move_to_end(key)
                self.semantic_hits += 1
                self.logger.debug(f"语义命中: 相似度={similarity:.4f}")
                return entry.answer, entry.metadata
        
        self.misses += 1
        return None
    
    def set(
        self,
        query: str,
        query_embedding: List[float],
        answer: str,
        metadata: Dict[str, Any] = None,
    ) -> None:
        """设置缓存。
        
        Args:
            query: 查询文本
            query_embedding: 查询向量
            answer: 答案
            metadata: 元数据
        """
        key = self._hash_query(query)
        
        # 如果超出容量，删除最旧的
        if len(self.cache) >= self.capacity:
            self.cache.popitem(last=False)
        
        self.cache[key] = CacheEntry(
            key=key,
            query=query,
            query_embedding=query_embedding,
            answer=answer,
            metadata=metadata or {},
        )
        
        self.logger.debug(f"设置缓存: {query[:50]}...")
    
    def delete(self, query: str) -> bool:
        """删除缓存。"""
        key = self._hash_query(query)
        if key in self.cache:
            del self.cache[key]
            return True
        return False
    
    def clear(self) -> None:
        """清空缓存。"""
        self.cache.clear()
        self.hits = 0
        self.misses = 0
        self.semantic_hits = 0
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计。"""
        total = self.hits + self.misses
        return {
            "size": len(self.cache),
            "capacity": self.capacity,
            "hits": self.hits,
            "misses": self.misses,
            "semantic_hits": self.semantic_hits,
            "hit_rate": round(self.hits / total, 4) if total > 0 else 0,
            "semantic_hit_rate": round(self.semantic_hits / total, 4) if total > 0 else 0,
        }
    
    def _hash_query(self, query: str) -> str:
        """计算查询哈希。"""
        normalized = query.strip().lower()
        return hashlib.md5(normalized.encode()).hexdigest()
    
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """计算余弦相似度。"""
        import math
        
        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        norm1 = math.sqrt(sum(a * a for a in vec1))
        norm2 = math.sqrt(sum(b * b for b in vec2))
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)


class CacheWarmer:
    """缓存预热器。
    
    预热常用查询的缓存。
    """
    
    def __init__(self, cache: SemanticCache):
        """初始化缓存预热器。"""
        self.cache = cache
        self.logger = get_logger("cache_warmer")
    
    def warmup(self, queries: List[Dict[str, Any]]) -> int:
        """预热缓存。
        
        Args:
            queries: 查询列表 [{"query": "...", "embedding": [...], "answer": "..."}]
            
        Returns:
            预热数量
        """
        count = 0
        for item in queries:
            self.cache.set(
                query=item["query"],
                query_embedding=item["embedding"],
                answer=item["answer"],
                metadata=item.get("metadata", {}),
            )
            count += 1
        
        self.logger.info(f"缓存预热完成: {count} 条")
        return count


# 便捷函数
def create_semantic_cache(
    capacity: int = 1000,
    similarity_threshold: float = 0.85,
) -> SemanticCache:
    """创建语义缓存。"""
    return SemanticCache(capacity, similarity_threshold)
