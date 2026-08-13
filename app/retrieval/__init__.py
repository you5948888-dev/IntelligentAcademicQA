"""检索优化模块。

提供RAG检索优化功能：
- 上下文压缩
- 查询改写
- 高级检索算法
"""

from .context_compression import (
    ContextCompressor,
    QueryRewriter as SimpleQueryRewriter,
    compress_context as simple_compress,
    rewrite_query as simple_rewrite,
)

from .advanced_retriever import (
    BM25Retriever,
    HybridRetriever,
    QueryRewriter,
    ContextCompressor as AdvancedContextCompressor,
    RetrievalResult,
    create_hybrid_retriever,
    rewrite_query,
    compress_context,
)

__all__ = [
    # 简单版本
    "ContextCompressor",
    "SimpleQueryRewriter",
    "simple_compress",
    "simple_rewrite",
    # 高级版本
    "BM25Retriever",
    "HybridRetriever",
    "QueryRewriter",
    "AdvancedContextCompressor",
    "RetrievalResult",
    "create_hybrid_retriever",
    "rewrite_query",
    "compress_context",
]
