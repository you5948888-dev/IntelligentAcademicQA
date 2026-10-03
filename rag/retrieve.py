"""检索模块门面。

对外统一暴露 `rag/retrieval/` 子模块的核心入口，供脚本与 `app/` 层调用；
具体实现分散在 `rag/retrieval/` 各子模块中。
"""

from rag.retrieval.cache_manager import get_retrieval_cache_stats
from rag.retrieval.pipeline import get_llm, get_rag_chain, retrieve_documents
from rag.retrieval.search import reset_retrieval_caches

__all__ = [
    "get_llm",
    "retrieve_documents",
    "get_rag_chain",
    "reset_retrieval_caches",
    "get_retrieval_cache_stats",
]
