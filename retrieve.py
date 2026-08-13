"""Backward-compatible facade for retrieval modules.

This file keeps legacy imports stable while actual implementations are split
across `retrieval/` submodules.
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
