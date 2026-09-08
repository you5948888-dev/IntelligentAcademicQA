"""检索优化模块。

提供RAG检索优化功能：
- 上下文压缩
- 查询改写
- 高级检索算法
"""

from .advanced_retriever import (
    BM25Retriever,
    ContextCompressor,
    HybridRetriever,
    QueryRewriter,
    RetrievalResult,
    compress_context,
    create_hybrid_retriever,
    rewrite_query,
)
from .context_compression import (
    ContextCompressor as SimpleContextCompressor,
)
from .context_compression import (
    QueryRewriter as SimpleQueryRewriter,
)
from .context_compression import (
    compress_context as simple_compress,
)
from .context_compression import (
    rewrite_query as simple_rewrite,
)

__all__ = [
    # 简单版本（基于 langchain Document）
    "SimpleContextCompressor",
    "SimpleQueryRewriter",
    "simple_compress",
    "simple_rewrite",
    # 高级版本（基于 RetrievalResult）
    "BM25Retriever",
    "HybridRetriever",
    "QueryRewriter",
    "ContextCompressor",
    "RetrievalResult",
    "create_hybrid_retriever",
    "rewrite_query",
    "compress_context",
]
