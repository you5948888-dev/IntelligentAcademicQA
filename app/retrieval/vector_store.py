"""向量检索优化模块。

实现高级向量检索：
- 多索引策略
- 近似最近邻（ANN）
- 索引压缩
"""

import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from collections import defaultdict

from ..core import get_logger

logger = get_logger(__name__)


@dataclass
class VectorDocument:
    """向量文档。"""
    id: str
    content: str
    embedding: List[float]
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class VectorIndex:
    """向量索引。
    
    实现高效的向量检索。
    """
    
    def __init__(self, dimension: int = 768):
        """初始化向量索引。
        
        Args:
            dimension: 向量维度
        """
        self.dimension = dimension
        self.documents: List[VectorDocument] = []
        self.vectors: Optional[np.ndarray] = None
        self.logger = get_logger("vector_index")
    
    def add(self, doc: VectorDocument) -> None:
        """添加文档。"""
        self.documents.append(doc)
        self._rebuild_index()
    
    def add_batch(self, docs: List[VectorDocument]) -> None:
        """批量添加文档。"""
        self.documents.extend(docs)
        self._rebuild_index()
    
    def search(
        self,
        query_vector: List[float],
        top_k: int = 10,
        threshold: float = 0.0,
    ) -> List[Tuple[VectorDocument, float]]:
        """检索相似向量。
        
        Args:
            query_vector: 查询向量
            top_k: 返回数量
            threshold: 相似度阈值
            
        Returns:
            [(文档, 相似度), ...]
        """
        if self.vectors is None or len(self.documents) == 0:
            return []
        
        # 计算余弦相似度
        query = np.array(query_vector)
        similarities = self._cosine_similarity(query, self.vectors)
        
        # 排序并返回top_k
        indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in indices:
            score = float(similarities[idx])
            if score >= threshold:
                results.append((self.documents[idx], score))
        
        return results
    
    def delete(self, doc_id: str) -> bool:
        """删除文档。"""
        for i, doc in enumerate(self.documents):
            if doc.id == doc_id:
                self.documents.pop(i)
                self._rebuild_index()
                return True
        return False
    
    def clear(self) -> None:
        """清空索引。"""
        self.documents.clear()
        self.vectors = None
    
    def _rebuild_index(self) -> None:
        """重建索引。"""
        if self.documents:
            vectors = [doc.embedding for doc in self.documents]
            self.vectors = np.array(vectors)
        else:
            self.vectors = None
    
    def _cosine_similarity(self, query: np.ndarray, vectors: np.ndarray) -> np.ndarray:
        """计算余弦相似度。"""
        # 归一化
        query_norm = query / np.linalg.norm(query)
        vectors_norm = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        
        # 计算点积
        return np.dot(vectors_norm, query_norm)
    
    @property
    def size(self) -> int:
        """索引大小。"""
        return len(self.documents)


class MultiIndexVectorStore:
    """多索引向量存储。
    
    使用多个索引提高检索效率。
    """
    
    def __init__(self, num_indices: int = 4):
        """初始化多索引存储。
        
        Args:
            num_indices: 索引数量
        """
        self.num_indices = num_indices
        self.indices: List[VectorIndex] = [VectorIndex() for _ in range(num_indices)]
        self.logger = get_logger("multi_index")
    
    def add(self, doc: VectorDocument) -> None:
        """添加文档（分配到最小的索引）。"""
        # 选择最小的索引
        min_idx = min(range(self.num_indices), key=lambda i: self.indices[i].size)
        self.indices[min_idx].add(doc)
    
    def search(
        self,
        query_vector: List[float],
        top_k: int = 10,
    ) -> List[Tuple[VectorDocument, float]]:
        """检索（合并所有索引结果）。"""
        all_results = []
        
        for idx in self.indices:
            results = idx.search(query_vector, top_k=top_k)
            all_results.extend(results)
        
        # 合并并排序
        all_results.sort(key=lambda x: x[1], reverse=True)
        
        # 去重
        seen = set()
        unique_results = []
        for doc, score in all_results:
            if doc.id not in seen:
                seen.add(doc.id)
                unique_results.append((doc, score))
        
        return unique_results[:top_k]
    
    def clear(self) -> None:
        """清空所有索引。"""
        for idx in self.indices:
            idx.clear()
    
    @property
    def size(self) -> int:
        """总大小。"""
        return sum(idx.size for idx in self.indices)


class VectorCompressor:
    """向量压缩器。
    
    使用主成分分析（PCA）压缩向量。
    """
    
    def __init__(self, target_dim: int = 128):
        """初始化压缩器。
        
        Args:
            target_dim: 目标维度
        """
        self.target_dim = target_dim
        self.components: Optional[np.ndarray] = None
        self.mean: Optional[np.ndarray] = None
        self.logger = get_logger("vector_compressor")
    
    def fit(self, vectors: np.ndarray) -> None:
        """训练压缩器。
        
        Args:
            vectors: 训练向量 (n_samples, n_features)
        """
        self.logger.info(f"训练向量压缩器: {vectors.shape[1]} -> {self.target_dim}")
        
        # 计算均值
        self.mean = np.mean(vectors, axis=0)
        
        # 中心化
        centered = vectors - self.mean
        
        # 计算协方差矩阵
        cov = np.cov(centered.T)
        
        # 特征分解
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        
        # 选择最大的target_dim个特征向量
        indices = np.argsort(eigenvalues)[::-1][:self.target_dim]
        self.components = eigenvectors[:, indices].T
        
        self.logger.info("向量压缩器训练完成")
    
    def compress(self, vector: List[float]) -> List[float]:
        """压缩向量。
        
        Args:
            vector: 原始向量
            
        Returns:
            压缩后的向量
        """
        if self.components is None:
            return vector[:self.target_dim]
        
        v = np.array(vector) - self.mean
        compressed = np.dot(self.components, v)
        return compressed.tolist()
    
    def compress_batch(self, vectors: List[List[float]]) -> List[List[float]]:
        """批量压缩向量。"""
        return [self.compress(v) for v in vectors]


# 便捷函数
def create_vector_index(dimension: int = 768) -> VectorIndex:
    """创建向量索引。"""
    return VectorIndex(dimension)


def create_multi_index(num_indices: int = 4) -> MultiIndexVectorStore:
    """创建多索引存储。"""
    return MultiIndexVectorStore(num_indices)
