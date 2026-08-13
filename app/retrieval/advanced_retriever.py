"""高级检索模块。

实现多种检索策略：
- 向量检索
- BM25检索
- 混合检索
- 查询改写
- 上下文压缩
- 多路召回融合
"""

import re
import math
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from collections import Counter

from ..core import get_logger

logger = get_logger(__name__)


@dataclass
class RetrievalResult:
    """检索结果。"""
    content: str
    score: float
    source: str = ""
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class BM25Retriever:
    """BM25检索器。
    
    实现经典的BM25算法，支持中文分词。
    """
    
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        """初始化BM25检索器。
        
        Args:
            k1: 词频饱和参数
            b: 文档长度归一化参数
        """
        self.k1 = k1
        self.b = b
        self.logger = get_logger("retrieval.bm25")
        
        # 索引数据
        self.documents: List[str] = []
        self.doc_ids: List[str] = []
        self.tokenized_docs: List[List[str]] = []
        self.doc_freqs: List[Counter] = []
        self.idf: Dict[str, float] = {}
        self.avgdl: float = 0
        self.doc_count: int = 0
    
    def build_index(self, documents: List[Tuple[str, str]]) -> None:
        """构建索引。
        
        Args:
            documents: [(doc_id, content), ...] 文档列表
        """
        self.logger.info(f"构建BM25索引: {len(documents)} 个文档")
        
        self.documents = [d[1] for d in documents]
        self.doc_ids = [d[0] for d in documents]
        self.doc_count = len(documents)
        
        # 分词
        self.tokenized_docs = [self._tokenize(doc) for doc in self.documents]
        
        # 计算文档频率
        self.doc_freqs = [Counter(tokens) for tokens in self.tokenized_docs]
        
        # 计算平均文档长度
        total_len = sum(len(tokens) for tokens in self.tokenized_docs)
        self.avgdl = total_len / self.doc_count if self.doc_count > 0 else 0
        
        # 计算IDF
        self._calculate_idf()
        
        self.logger.info(f"索引构建完成: {len(self.idf)} 个唯一词项")
    
    def search(self, query: str, top_k: int = 10) -> List[RetrievalResult]:
        """检索。
        
        Args:
            query: 查询文本
            top_k: 返回数量
            
        Returns:
            检索结果列表
        """
        if not self.tokenized_docs:
            return []
        
        query_tokens = self._tokenize(query)
        
        # 计算每个文档的BM25分数
        scores = []
        for i, doc_tokens in enumerate(self.tokenized_docs):
            score = self._calculate_bm25_score(query_tokens, doc_tokens, i)
            scores.append((score, i))
        
        # 排序并返回top_k
        scores.sort(reverse=True)
        
        results = []
        for score, idx in scores[:top_k]:
            if score > 0:
                results.append(RetrievalResult(
                    content=self.documents[idx],
                    score=score,
                    source=self.doc_ids[idx],
                    metadata={"bm25_score": score}
                ))
        
        return results
    
    def _tokenize(self, text: str) -> List[str]:
        """中文分词。
        
        使用简单规则分词：2-gram + 单字
        """
        text = text.lower()
        text = re.sub(r'[^\w\u4e00-\u9fff]+', ' ', text)
        
        # 提取中文词
        chinese_runs = re.findall(r'[\u4e00-\u9fff]+', text)
        
        tokens = []
        for run in chinese_runs:
            # 2-gram
            for i in range(len(run) - 1):
                tokens.append(run[i:i+2])
            # 单字
            tokens.extend(list(run))
        
        # 提取英文词
        english_words = re.findall(r'[a-z]+', text)
        tokens.extend(english_words)
        
        return tokens
    
    def _calculate_idf(self) -> None:
        """计算IDF。"""
        df = Counter()
        for doc_tokens in self.tokenized_docs:
            unique_tokens = set(doc_tokens)
            for token in unique_tokens:
                df[token] += 1
        
        for token, freq in df.items():
            # IDF公式：log((N - n + 0.5) / (n + 0.5) + 1)
            self.idf[token] = math.log(
                (self.doc_count - freq + 0.5) / (freq + 0.5) + 1
            )
    
    def _calculate_bm25_score(
        self,
        query_tokens: List[str],
        doc_tokens: List[str],
        doc_idx: int
    ) -> float:
        """计算BM25分数。"""
        doc_len = len(doc_tokens)
        doc_freq = self.doc_freqs[doc_idx]
        
        score = 0.0
        for token in query_tokens:
            if token not in doc_freq:
                continue
            
            tf = doc_freq[token]
            idf = self.idf.get(token, 0)
            
            # BM25公式
            tf_norm = (tf * (self.k1 + 1)) / (
                tf + self.k1 * (1 - self.b + self.b * doc_len / self.avgdl)
            )
            
            score += idf * tf_norm
        
        return score


class HybridRetriever:
    """混合检索器。
    
    融合向量检索和BM25检索的结果。
    """
    
    def __init__(
        self,
        vector_weight: float = 0.6,
        bm25_weight: float = 0.3,
        lexical_weight: float = 0.1,
    ):
        """初始化混合检索器。
        
        Args:
            vector_weight: 向量检索权重
            bm25_weight: BM25检索权重
            lexical_weight: 词汇匹配权重
        """
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight
        self.lexical_weight = lexical_weight
        self.bm25 = BM25Retriever()
        self.logger = get_logger("retrieval.hybrid")
    
    def build_index(self, documents: List[Tuple[str, str]]) -> None:
        """构建索引。"""
        self.bm25.build_index(documents)
    
    def search(
        self,
        query: str,
        vector_results: List[RetrievalResult] = None,
        top_k: int = 10,
    ) -> List[RetrievalResult]:
        """混合检索。
        
        Args:
            query: 查询文本
            vector_results: 向量检索结果
            top_k: 返回数量
            
        Returns:
            混合检索结果
        """
        # BM25检索
        bm25_results = self.bm25.search(query, top_k * 2)
        
        # 合并结果
        all_docs = {}
        
        # 添加向量检索结果
        if vector_results:
            for result in vector_results:
                doc_id = result.source
                if doc_id not in all_docs:
                    all_docs[doc_id] = {
                        "content": result.content,
                        "vector_score": result.score,
                        "bm25_score": 0,
                        "lexical_score": 0,
                        "source": doc_id,
                    }
        
        # 添加BM25检索结果
        for result in bm25_results:
            doc_id = result.source
            if doc_id not in all_docs:
                all_docs[doc_id] = {
                    "content": result.content,
                    "vector_score": 0,
                    "bm25_score": result.score,
                    "lexical_score": 0,
                    "source": doc_id,
                }
            else:
                all_docs[doc_id]["bm25_score"] = result.score
        
        # 计算词汇匹配分数
        query_tokens = set(self.bm25._tokenize(query))
        for doc_id, doc_info in all_docs.items():
            doc_tokens = set(self.bm25._tokenize(doc_info["content"][:200]))
            if query_tokens and doc_tokens:
                overlap = len(query_tokens & doc_tokens) / len(query_tokens)
                doc_info["lexical_score"] = overlap
        
        # 归一化分数
        self._normalize_scores(all_docs)
        
        # 计算最终分数
        results = []
        for doc_id, doc_info in all_docs.items():
            final_score = (
                self.vector_weight * doc_info["vector_score"] +
                self.bm25_weight * doc_info["bm25_score"] +
                self.lexical_weight * doc_info["lexical_score"]
            )
            
            results.append(RetrievalResult(
                content=doc_info["content"],
                score=final_score,
                source=doc_id,
                metadata={
                    "vector_score": doc_info["vector_score"],
                    "bm25_score": doc_info["bm25_score"],
                    "lexical_score": doc_info["lexical_score"],
                }
            ))
        
        # 排序
        results.sort(key=lambda x: x.score, reverse=True)
        
        return results[:top_k]
    
    def _normalize_scores(self, all_docs: Dict) -> None:
        """归一化分数到0-1范围。"""
        for score_key in ["vector_score", "bm25_score"]:
            scores = [d[score_key] for d in all_docs.values() if d[score_key] > 0]
            if scores:
                max_score = max(scores)
                min_score = min(scores)
                range_score = max_score - min_score if max_score != min_score else 1
                
                for doc_info in all_docs.values():
                    if doc_info[score_key] > 0:
                        doc_info[score_key] = (doc_info[score_key] - min_score) / range_score


class QueryRewriter:
    """查询改写器。
    
    优化查询以提升检索效果。
    """
    
    def __init__(self):
        """初始化查询改写器。"""
        self.logger = get_logger("retrieval.query_rewriter")
        
        # 同义词词典
        self.synonyms = {
            "学分": ["学分", "学时", "学分要求"],
            "毕业": ["毕业", "结业", "完成学业"],
            "课程": ["课程", "科目", "课"],
            "专业": ["专业", "方向", "学科"],
        }
        
        # 停用词
        self.stopwords = {"的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一", "一个", "上", "也", "很", "到", "说", "要", "去", "你", "会", "着", "没有", "看", "好", "自己", "这"}
    
    def rewrite(self, query: str, method: str = "expand") -> List[str]:
        """改写查询。
        
        Args:
            query: 原始查询
            method: 改写方法 (expand/synonym/reduce)
            
        Returns:
            改写后的查询列表
        """
        if method == "expand":
            return self._expand_query(query)
        elif method == "synonym":
            return self._synonym替换(query)
        elif method == "reduce":
            return self._reduce_query(query)
        else:
            return [query]
    
    def _expand_query(self, query: str) -> List[str]:
        """扩展查询。"""
        queries = [query]
        
        # 添加相关词
        for keyword, synonyms in self.synonyms.items():
            if keyword in query:
                for synonym in synonyms:
                    if synonym != keyword:
                        expanded = query.replace(keyword, synonym)
                        if expanded not in queries:
                            queries.append(expanded)
        
        return queries
    
    def _synonym替换(self, query: str) -> List[str]:
        """同义词替换。"""
        queries = [query]
        
        for keyword, synonyms in self.synonyms.items():
            if keyword in query:
                for synonym in synonyms:
                    replaced = query.replace(keyword, synonym)
                    if replaced not in queries:
                        queries.append(replaced)
        
        return queries
    
    def _reduce_query(self, query: str) -> List[str]:
        """精简查询（去除停用词）。"""
        tokens = list(query)
        filtered = [t for t in tokens if t not in self.stopwords]
        reduced = "".join(filtered)
        
        return [query, reduced] if reduced != query else [query]
    
    def generate_multi_queries(self, query: str, num: int = 3) -> List[str]:
        """生成多个查询变体。
        
        用于Multi-Query检索策略。
        """
        queries = set()
        queries.add(query)
        
        # 同义词替换
        for q in self._expand_query(query):
            queries.add(q)
        
        # 精简查询
        for q in self._reduce_query(query):
            queries.add(q)
        
        # 限制数量
        return list(queries)[:num]


class ContextCompressor:
    """上下文压缩器。
    
    压缩检索结果，去除冗余信息。
    """
    
    def __init__(self):
        """初始化上下文压缩器。"""
        self.logger = get_logger("retrieval.compressor")
    
    def compress(
        self,
        results: List[RetrievalResult],
        query: str,
        max_tokens: int = 2000,
    ) -> List[RetrievalResult]:
        """压缩检索结果。
        
        Args:
            results: 检索结果
            query: 查询文本
            max_tokens: 最大token数
            
        Returns:
            压缩后的结果
        """
        if not results:
            return []
        
        # 1. 去重
        unique_results = self._deduplicate(results)
        
        # 2. 基于相关性排序
        scored_results = self._score_relevance(unique_results, query)
        
        # 3. 贪心选择
        selected = []
        current_tokens = 0
        
        for result in scored_results:
            tokens = self._estimate_tokens(result.content)
            if current_tokens + tokens <= max_tokens:
                selected.append(result)
                current_tokens += tokens
            else:
                # 尝试截断
                remaining = max_tokens - current_tokens
                if remaining > 50:
                    truncated = self._truncate_text(result.content, remaining)
                    selected.append(RetrievalResult(
                        content=truncated,
                        score=result.score,
                        source=result.source,
                        metadata=result.metadata,
                    ))
                break
        
        return selected
    
    def _deduplicate(self, results: List[RetrievalResult]) -> List[RetrievalResult]:
        """去重。"""
        seen = set()
        unique = []
        
        for result in results:
            # 使用内容前100字符作为签名
            signature = result.content[:100]
            if signature not in seen:
                seen.add(signature)
                unique.append(result)
        
        return unique
    
    def _score_relevance(
        self,
        results: List[RetrievalResult],
        query: str,
    ) -> List[RetrievalResult]:
        """计算相关性分数。"""
        query_keywords = set(re.findall(r'[\u4e00-\u9fff]{2,}', query))
        
        scored = []
        for result in results:
            content_keywords = set(re.findall(r'[\u4e00-\u9fff]{2,}', result.content[:200]))
            
            if query_keywords:
                overlap = len(query_keywords & content_keywords) / len(query_keywords)
                relevance_score = result.score * 0.7 + overlap * 0.3
            else:
                relevance_score = result.score
            
            scored.append((relevance_score, result))
        
        scored.sort(key=lambda x: x[0], reverse=True)
        
        return [r for _, r in scored]
    
    def _estimate_tokens(self, text: str) -> int:
        """估算token数。"""
        chinese = len(re.findall(r'[\u4e00-\u9fff]', text))
        other = len(text) - chinese
        return int(chinese * 1.5 + other / 4)
    
    def _truncate_text(self, text: str, max_tokens: int) -> str:
        """截断文本。"""
        max_chars = int(max_tokens * 2)
        
        if len(text) <= max_chars:
            return text
        
        # 尝试在句号处截断
        truncated = text[:max_chars]
        last_period = max(
            truncated.rfind('。'),
            truncated.rfind('！'),
            truncated.rfind('？'),
        )
        
        if last_period > max_chars * 0.5:
            return truncated[:last_period + 1]
        
        return truncated + "..."


# 便捷函数
def create_hybrid_retriever(
    vector_weight: float = 0.6,
    bm25_weight: float = 0.3,
) -> HybridRetriever:
    """创建混合检索器。"""
    return HybridRetriever(vector_weight, bm25_weight)


def rewrite_query(query: str, method: str = "expand") -> List[str]:
    """改写查询。"""
    rewriter = QueryRewriter()
    return rewriter.rewrite(query, method)


def compress_context(
    results: List[RetrievalResult],
    query: str,
    max_tokens: int = 2000,
) -> List[RetrievalResult]:
    """压缩上下文。"""
    compressor = ContextCompressor()
    return compressor.compress(results, query, max_tokens)
