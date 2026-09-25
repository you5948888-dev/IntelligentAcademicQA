"""检索模块门面。

对外统一暴露 `retrieval/` 子模块的核心入口，供根目录脚本与 `app/` 层调用；
具体实现分散在 `retrieval/` 各子模块中。
"""

from retrieval.cache_manager import get_retrieval_cache_stats
from retrieval.pipeline import get_llm, get_rag_chain, retrieve_documents
from retrieval.search import reset_retrieval_caches

__all__ = [
    "get_llm",
    "retrieve_documents",
    "get_rag_chain",
    "reset_retrieval_caches",
    "get_retrieval_cache_stats",
]
