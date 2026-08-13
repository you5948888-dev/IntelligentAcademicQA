"""检索优化模块。

提供RAG检索优化功能：
- 上下文压缩
- 查询改写
"""

from .context_compression import (
    ContextCompressor,
    QueryRewriter,
    compress_context,
    rewrite_query,
)

__all__ = [
    "ContextCompressor",
    "QueryRewriter",
    "compress_context",
    "rewrite_query",
]
