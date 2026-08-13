"""上下文压缩模块。

优化RAG检索结果：
- 去除冗余信息
- 提取关键内容
- 动态调整上下文长度
"""

import re
from typing import List, Dict, Any, Optional
from langchain_core.documents import Document

from ..core import get_logger

logger = get_logger(__name__)


class ContextCompressor:
    """上下文压缩器。
    
    使用示例：
        compressor = ContextCompressor()
        compressed = compressor.compress(documents, query, max_tokens=2000)
    """
    
    def __init__(self):
        """初始化压缩器。"""
        self.logger = get_logger("context_compressor")
    
    def compress(
        self,
        documents: List[Document],
        query: str,
        max_tokens: int = 2000,
        strategy: str = "smart"
    ) -> List[Document]:
        """压缩文档列表。
        
        Args:
            documents: 原始文档列表
            query: 用户查询
            max_tokens: 最大token数
            strategy: 压缩策略 (smart/deduplicate/truncate)
            
        Returns:
            压缩后的文档列表
        """
        if not documents:
            return []
        
        self.logger.info(f"压缩前: {len(documents)} 个文档")
        
        # 1. 去重
        deduplicated = self._deduplicate(documents)
        self.logger.info(f"去重后: {len(deduplicated)} 个文档")
        
        # 2. 根据策略压缩
        if strategy == "smart":
            compressed = self._smart_compress(deduplicated, query, max_tokens)
        elif strategy == "deduplicate":
            compressed = deduplicated
        elif strategy == "truncate":
            compressed = self._truncate_compress(deduplicated, max_tokens)
        else:
            compressed = deduplicated
        
        self.logger.info(f"压缩后: {len(compressed)} 个文档")
        
        return compressed
    
    def _deduplicate(self, documents: List[Document]) -> List[Document]:
        """去除重复文档。"""
        if len(documents) <= 1:
            return documents
        
        unique_docs = []
        seen_contents = set()
        
        for doc in documents:
            content_key = doc.page_content[:200].strip()
            
            if content_key not in seen_contents:
                seen_contents.add(content_key)
                unique_docs.append(doc)
        
        return unique_docs
    
    def _smart_compress(
        self,
        documents: List[Document],
        query: str,
        max_tokens: int
    ) -> List[Document]:
        """智能压缩。"""
        if not documents:
            return []
        
        # 计算相关性分数
        scored_docs = []
        for doc in documents:
            score = self._calculate_relevance(doc.page_content, query)
            scored_docs.append((score, doc))
        
        # 按分数降序排序
        scored_docs.sort(key=lambda x: x[0], reverse=True)
        
        # 贪心选择
        selected = []
        current_tokens = 0
        
        for score, doc in scored_docs:
            doc_tokens = self._estimate_tokens(doc.page_content)
            
            if current_tokens + doc_tokens <= max_tokens:
                selected.append(doc)
                current_tokens += doc_tokens
            else:
                remaining_tokens = max_tokens - current_tokens
                if remaining_tokens > 100:
                    truncated_content = self._truncate_text(
                        doc.page_content, 
                        remaining_tokens
                    )
                    truncated_doc = Document(
                        page_content=truncated_content,
                        metadata=doc.metadata
                    )
                    selected.append(truncated_doc)
                break
        
        return selected
    
    def _truncate_compress(
        self,
        documents: List[Document],
        max_tokens: int
    ) -> List[Document]:
        """截断压缩。"""
        selected = []
        current_tokens = 0
        
        for doc in documents:
            doc_tokens = self._estimate_tokens(doc.page_content)
            
            if current_tokens + doc_tokens <= max_tokens:
                selected.append(doc)
                current_tokens += doc_tokens
            else:
                remaining_tokens = max_tokens - current_tokens
                if remaining_tokens > 50:
                    truncated_content = self._truncate_text(
                        doc.page_content,
                        remaining_tokens
                    )
                    truncated_doc = Document(
                        page_content=truncated_content,
                        metadata=doc.metadata
                    )
                    selected.append(truncated_doc)
                break
        
        return selected
    
    def _calculate_relevance(self, content: str, query: str) -> float:
        """计算内容与查询的相关性分数。"""
        score = 0.0
        
        # 关键词匹配
        query_words = set(re.findall(r'[\u4e00-\u9fff]{2,}', query))
        content_words = set(re.findall(r'[\u4e00-\u9fff]{2,}', content))
        
        if query_words:
            overlap = len(query_words & content_words)
            score += overlap / len(query_words) * 0.5
        
        # 长度权重
        content_length = len(content)
        if 100 < content_length < 1000:
            score += 0.2
        
        return score
    
    def _estimate_tokens(self, text: str) -> int:
        """估算文本的token数。"""
        chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
        other_chars = len(text) - chinese_chars
        
        return int(chinese_chars * 1.5 + other_chars / 4)
    
    def _truncate_text(self, text: str, max_tokens: int) -> str:
        """截断文本到指定token数。"""
        max_chars = int(max_tokens * 2)
        
        if len(text) <= max_chars:
            return text
        
        truncated = text[:max_chars]
        last_period = max(
            truncated.rfind('。'),
            truncated.rfind('！'),
            truncated.rfind('？'),
            truncated.rfind('.'),
        )
        
        if last_period > max_chars * 0.5:
            return truncated[:last_period + 1]
        
        return truncated + "..."


class QueryRewriter:
    """查询改写器。"""
    
    def __init__(self):
        """初始化查询改写器。"""
        self.logger = get_logger("query_rewriter")
    
    def rewrite_for_retrieval(self, query: str, history: List[Dict] = None) -> str:
        """改写查询用于检索。"""
        rewritten = query
        
        # 指代消解
        if history:
            rewritten = self._resolve_references(rewritten, history)
        
        # 查询扩展
        rewritten = self._expand_query(rewritten)
        
        return rewritten
    
    def _resolve_references(self, query: str, history: List[Dict]) -> str:
        """消解指代词。"""
        last_entities = []
        for msg in reversed(history[-4:]):
            content = msg.get('content', '')
            entities = re.findall(r'[\u4e00-\u9fff]{2,}专业', content)
            last_entities.extend(entities)
        
        if last_entities:
            last_entity = last_entities[0]
            query = query.replace('它', last_entity)
            query = query.replace('这个专业', last_entity)
            query = query.replace('该专业', last_entity)
        
        return query
    
    def _expand_query(self, query: str) -> str:
        """扩展查询。"""
        expansions = {
            '学分': '学分 要求 最低',
            '毕业': '毕业 条件 要求',
            '课程': '课程 必修 选修',
        }
        
        expanded = query
        for keyword, expansion in expansions.items():
            if keyword in query and expansion not in query:
                expanded = query + ' ' + expansion
                break
        
        return expanded


# 便捷函数
def compress_context(
    documents: List[Document],
    query: str,
    max_tokens: int = 2000
) -> List[Document]:
    """压缩上下文。"""
    compressor = ContextCompressor()
    return compressor.compress(documents, query, max_tokens)


def rewrite_query(query: str, history: List[Dict] = None) -> str:
    """改写查询。"""
    rewriter = QueryRewriter()
    return rewriter.rewrite_for_retrieval(query, history)
