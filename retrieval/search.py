"""检索算法细节。

答辩定位：
- 向量检索：`fetch_documents_with_scores` 从 Chroma 召回语义相近片段。
- 关键词检索：`bm25_search` 用中文 token 和 BM25 补齐精确词命中。
- 混合检索：`advanced_hybrid_search` 融合向量分、BM25 分、文本重合度和元数据加权。
- 重排：`rerank_documents` 使用 BGE reranker，没有模型时退化为关键词重合排序。
"""

import math
import re
from functools import lru_cache
from typing import Any

import torch
from langchain_chroma import Chroma
from langchain_core.documents import Document
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from indexing import get_embedding_model

from .cache_manager import (
    HYBRID_RESULT_CACHE,
    build_cache_key,
    clear_all_layered_caches,
    get_vectorstore_fingerprint,
)
from .constants import (
    COMMON_KEYWORDS,
    COMPARISON_KEYWORDS,
    COURSE_KEYWORDS,
    MAJOR_KEYWORD_MAP,
    RERANKER_MODEL_DIR,
    UPLOAD_KEYWORDS,
    VECTORSTORE_DIR,
)
from .intent import (
    apply_program_scope_filter,
    extract_major_filter,
    find_mentioned_majors,
    normalize_query,
)


@lru_cache(maxsize=1)
def get_vectorstore() -> Chroma:
    """缓存 Chroma 连接，避免每次问答重复加载向量库。"""

    return Chroma(
        persist_directory=str(VECTORSTORE_DIR),
        embedding_function=get_embedding_model(),
        collection_name="academic_qa",
    )


def reset_retrieval_caches() -> None:
    """清空向量库连接、BM25 文档缓存和多层检索缓存。"""

    get_vectorstore.cache_clear()
    load_all_documents_for_bm25.cache_clear()
    clear_all_layered_caches()


def tokenize_for_bm25(text: str) -> list[str]:
    """中文 BM25 分词：保留粗粒度词、连续中文 bigram 和单字，提高关键词召回。"""

    normalized = normalize_query(text.lower())
    normalized = re.sub(r"[^\w\u4e00-\u9fff]+", " ", normalized)

    coarse_tokens = [token for token in normalized.split() if token]
    chinese_runs = re.findall(r"[\u4e00-\u9fff]{2,}", normalized)
    bigrams: list[str] = []
    for run in chinese_runs:
        bigrams.extend(run[index : index + 2] for index in range(len(run) - 1))

    singles = re.findall(r"[\u4e00-\u9fff]", normalized)
    return coarse_tokens + bigrams + singles


def fetch_documents(
    vectorstore: Chroma,
    search_text: str,
    where_filter: dict | None,
    search_type: str,
    k: int,
) -> list[Document]:
    """统一封装 Chroma 检索；hybrid 模式在这里先按 MMR 拉取多样化候选。"""

    effective_type = "mmr" if search_type == "hybrid" else search_type
    kwargs: dict[str, Any] = {"k": k}

    if effective_type == "mmr":
        kwargs.update({"fetch_k": max(12, k * 4), "lambda_mult": 0.6})
    if where_filter:
        kwargs["filter"] = where_filter

    return vectorstore.search(search_text, search_type=effective_type, **kwargs)


def fetch_documents_with_scores(
    vectorstore: Chroma,
    search_text: str,
    where_filter: dict | None,
    k: int,
) -> list[tuple[Document, float]]:
    """向量检索并返回距离分数。

    Chroma 返回的是 distance，数值越小越相似；后面会统一归一化成“越大越好”的 vector_score。
    """

    kwargs: dict[str, Any] = {"k": k}
    if where_filter:
        kwargs["filter"] = where_filter

    try:
        return vectorstore.similarity_search_with_score(search_text, **kwargs)
    except Exception:
        fallback_docs = fetch_documents(vectorstore, search_text, where_filter, "similarity", k)
        return [(document, float(index + 1)) for index, document in enumerate(fallback_docs)]


def document_signature(document: Document) -> str:
    """生成片段签名，用于多路召回后去重。"""

    return "||".join(
        [
            str(document.metadata.get("source_file", "")),
            str(document.metadata.get("page", document.metadata.get("page_number", ""))),
            document.page_content[:180],
        ]
    )


def deduplicate_documents(documents: list[Document]) -> list[Document]:
    """按来源文件、页码和前 180 字去重，避免同一证据重复进入 prompt。"""

    seen: set[str] = set()
    unique_docs: list[Document] = []

    for document in documents:
        signature = document_signature(document)
        if signature in seen:
            continue
        seen.add(signature)
        unique_docs.append(document)

    return unique_docs


@lru_cache(maxsize=1)
def load_all_documents_for_bm25() -> tuple[
    list[Document], list[list[str]], dict[str, float], float
]:
    """把 Chroma 中的全部片段加载出来，预计算 BM25 需要的 tokens、idf 和平均长度。"""

    vectorstore = get_vectorstore()
    payload = vectorstore.get(include=["documents", "metadatas"])
    documents: list[Document] = []

    for content, metadata in zip(
        payload.get("documents", []), payload.get("metadatas", []), strict=False
    ):
        documents.append(Document(page_content=content, metadata=metadata or {}))

    tokenized_docs = [tokenize_for_bm25(document.page_content) for document in documents]
    document_count = len(tokenized_docs)
    avgdl = (
        sum(len(tokens) for tokens in tokenized_docs) / document_count if document_count else 1.0
    )

    df: dict[str, int] = {}
    for tokens in tokenized_docs:
        for token in set(tokens):
            df[token] = df.get(token, 0) + 1

    idf = (
        {
            token: math.log(1 + (document_count - freq + 0.5) / (freq + 0.5))
            for token, freq in df.items()
        }
        if document_count
        else {}
    )

    return documents, tokenized_docs, idf, avgdl


def match_scope_filter(metadata: dict[str, Any], where_filter: dict | None) -> bool:
    """让 BM25 检索也遵守与 Chroma 相同的 metadata filter。"""

    if not where_filter:
        return True

    if "$and" in where_filter:
        clauses = where_filter.get("$and") or []
        return all(
            match_scope_filter(metadata, clause) for clause in clauses if isinstance(clause, dict)
        )

    if "$or" in where_filter:
        clauses = where_filter.get("$or") or []
        return any(
            match_scope_filter(metadata, clause) for clause in clauses if isinstance(clause, dict)
        )

    for key, condition in where_filter.items():
        if isinstance(condition, dict):
            if "$eq" in condition and metadata.get(key) != condition["$eq"]:
                return False
            if "$ne" in condition and metadata.get(key) == condition["$ne"]:
                return False
            if "$in" in condition and metadata.get(key) not in (condition["$in"] or []):
                return False
        elif metadata.get(key) != condition:
            return False
    return True


def bm25_search(query: str, where_filter: dict | None, top_k: int) -> list[tuple[Document, float]]:
    """BM25 关键词检索，主要补足专业名、学分、页码等精确词命中场景。"""

    documents, tokenized_docs, idf, avgdl = load_all_documents_for_bm25()
    query_tokens = tokenize_for_bm25(query)
    if not query_tokens:
        return []

    k1 = 1.5
    b = 0.75
    # k1 控制词频饱和度，b 控制文档长度归一化；这里用 BM25 常见默认值。
    scored: list[tuple[Document, float]] = []

    for document, doc_tokens in zip(documents, tokenized_docs, strict=False):
        if not match_scope_filter(document.metadata, where_filter):
            continue

        tf_map: dict[str, int] = {}
        for token in doc_tokens:
            tf_map[token] = tf_map.get(token, 0) + 1

        score = 0.0
        doc_len = max(1, len(doc_tokens))
        for token in query_tokens:
            tf = tf_map.get(token, 0)
            if tf == 0:
                continue
            token_idf = idf.get(token, 0.0)
            numerator = tf * (k1 + 1)
            denominator = tf + k1 * (1 - b + b * doc_len / avgdl)
            score += token_idf * numerator / denominator
        # 分数只用于候选排序，最终还会与向量分和元数据加权融合。

        if score > 0:
            scored.append((document, score))

    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top_k]


def detect_query_hints(query: str) -> dict[str, Any]:
    """从问题中提取提示信号，供后续表格加权、目录加权和对比召回使用。"""

    mentioned_majors = find_mentioned_majors(query)
    asks_page = any(keyword in query for keyword in ["哪一页", "第几页", "页码", "页数", "在哪页"])
    asks_location = any(keyword in query for keyword in ["在哪", "位置", "目录", "哪一部分"])
    return {
        "mentioned_major": mentioned_majors[0] if mentioned_majors else "",
        "mentioned_majors": mentioned_majors,
        "is_handbook": any(keyword in query for keyword in COMMON_KEYWORDS),
        "is_uploaded": any(keyword in query for keyword in UPLOAD_KEYWORDS),
        "is_comparison": any(keyword in query for keyword in COMPARISON_KEYWORDS),
        "is_curriculum": any(keyword in query for keyword in COURSE_KEYWORDS),
        "needs_table_bias": any(
            keyword in query for keyword in ["学分", "学时", "占比", "模块", "课程", "毕业要求"]
        ),
        "asks_page": asks_page,
        "asks_location": asks_location,
        "needs_toc_bias": asks_page or asks_location,
    }


def metadata_boost(
    document: Document, intent_info: dict[str, Any], query_hints: dict[str, Any]
) -> tuple[float, list[str]]:
    """根据元数据给候选片段加分，例如命中专业、全校手册或用户上传范围。"""

    score = 0.0
    reasons: list[str] = []
    metadata = document.metadata

    college = str(metadata.get("college", ""))
    major = str(metadata.get("major", ""))
    source_category = str(metadata.get("source_category", ""))

    if intent_info["retrieval_focus"] == "handbook" and college == "全校通用":
        score += 0.18
        reasons.append("命中手册域")

    if intent_info["retrieval_focus"] == "uploaded" and college == "用户上传":
        score += 0.20
        reasons.append("命中上传域")

    if intent_info["retrieval_focus"] == "major" and source_category == "major":
        score += 0.12
        reasons.append("命中专业方案域")

    mentioned_majors = (
        intent_info.get("mentioned_majors") or query_hints.get("mentioned_majors") or []
    )
    matched_major_count = sum(
        1 for mentioned_major in mentioned_majors if mentioned_major and mentioned_major in major
    )
    if matched_major_count > 0:
        score += 0.18 * min(matched_major_count, 2)
        reasons.append("命中专业元数据")

    scope = intent_info.get("mentioned_scope", "unknown")
    if scope == "uploaded" and college == "用户上传":
        score += 0.12
        reasons.append("命中上传范围")
    if scope == "common" and college == "全校通用":
        score += 0.12
        reasons.append("命中通用范围")

    return score, reasons


def field_boost(
    query: str, document: Document, query_hints: dict[str, Any]
) -> tuple[float, list[str]]:
    """根据正文、文件名、页码和表格类型加分，提升答辩中常问的学分/目录类命中率。"""

    score = 0.0
    reasons: list[str] = []
    metadata = document.metadata
    content = document.page_content
    source_file = str(metadata.get("source_file", ""))
    major = str(metadata.get("major", ""))
    doc_type = str(metadata.get("doc_type", "text"))
    page = int(metadata.get("page", metadata.get("page_number", 0)) or 0)

    if any(mentioned_major in source_file for mentioned_major in query_hints["mentioned_majors"]):
        score += 0.08
        reasons.append("文件名匹配专业")
    if any(mentioned_major in major for mentioned_major in query_hints["mentioned_majors"]):
        score += 0.10
        reasons.append("major 字段匹配")
    if query_hints["needs_table_bias"] and doc_type == "table":
        score += 0.12
        reasons.append("表格字段加权")
    if any(
        token in content[:120]
        for token in ["培养方案", "学生手册", "毕业要求", "课程设置"]
        if token in query
    ):
        score += 0.08
        reasons.append("标题区域关键词命中")
    if any(token in source_file for token in ["学生手册"] if token in query):
        score += 0.06
        reasons.append("文件名关键词命中")
    if query_hints["needs_toc_bias"] and ("目录" in content[:200] or "目录" in source_file):
        score += 0.20
        reasons.append("目录优先")
    if query_hints["needs_toc_bias"] and page and page <= 6:
        score += 0.08
        reasons.append("前置页优先")
    if query_hints["needs_toc_bias"] and any(
        keyword in content
        for keyword in ["奖学金", "助学金", "评定办法", "奖助"]
        if keyword in query
    ):
        score += 0.06
        reasons.append("制度关键词命中")

    return score, reasons


def build_comparison_queries(
    query: str, mentioned_majors: list[str]
) -> list[tuple[str, dict | None]]:
    """多专业对比时拆成“每个专业单独查一次 + 原问题综合查一次”。"""

    if len(mentioned_majors) < 2:
        return [(query, apply_program_scope_filter(query, extract_major_filter(query)))]

    comparison_queries: list[tuple[str, dict | None]] = []
    for major_keyword in mentioned_majors[:3]:
        normalized_major = MAJOR_KEYWORD_MAP.get(major_keyword, "")
        major_query = normalize_query(
            query.replace("有什么区别", "")
            .replace("有何区别", "")
            .replace("区别是什么", "")
            .replace("对比", "")
            .replace("比较", "")
        )
        major_query = f"{major_keyword}专业培养方案毕业学分要求"
        comparison_queries.append(
            (
                major_query,
                apply_program_scope_filter(query, {"major": {"$eq": normalized_major}}),
            )
        )

    comparison_queries.append((query, apply_program_scope_filter(query, None)))
    return comparison_queries


def balanced_comparison_selection(
    reranked_docs: list[Document],
    comparison_majors: list[str],
    top_k: int,
) -> list[Document]:
    """对比题的平衡选择：每个被比较专业至少尽量保留一条证据。"""

    if len(comparison_majors) < 2:
        return reranked_docs[:top_k]

    selected: list[Document] = []
    used_signatures: set[str] = set()

    for major_keyword in comparison_majors[:3]:
        for document in reranked_docs:
            signature = document_signature(document)
            major_name = str(document.metadata.get("major", ""))
            if signature in used_signatures:
                continue
            if major_keyword in major_name:
                selected.append(document)
                used_signatures.add(signature)
                break

    for document in reranked_docs:
        signature = document_signature(document)
        if signature in used_signatures:
            continue
        selected.append(document)
        used_signatures.add(signature)
        if len(selected) >= top_k:
            break

    return selected[:top_k]


def lexical_overlap_score(query: str, content: str) -> float:
    """简单词面重合度，作为混合评分和 reranker 缺失时的兜底排序依据。"""

    tokens = [token for token in re.split(r"[，。！？；：、\s]", query) if token]
    if not tokens:
        return 0.0
    return sum(1 for token in tokens if token in content) / len(tokens)


def serialize_hybrid_hit(hit: dict[str, Any]) -> dict[str, Any]:
    """把 Document 候选转成可 JSON 缓存的数据。"""

    document = hit["document"]
    return {
        "signature": hit.get("signature", ""),
        "document": {
            "page_content": document.page_content,
            "metadata": document.metadata,
        },
        "vector_score": hit.get("vector_score"),
        "bm25_score": hit.get("bm25_score"),
        "lexical_score": hit.get("lexical_score"),
        "metadata_boost": hit.get("metadata_boost"),
        "field_boost": hit.get("field_boost"),
        "score_breakdown": hit.get("score_breakdown", []),
        "final_score": hit.get("final_score"),
    }


def deserialize_hybrid_hit(payload: dict[str, Any]) -> dict[str, Any]:
    """从缓存 JSON 还原 Document 候选。"""

    doc_payload = payload.get("document") or {}
    document = Document(
        page_content=str(doc_payload.get("page_content", "")),
        metadata=doc_payload.get("metadata") or {},
    )
    return {
        "signature": payload.get("signature", document_signature(document)),
        "document": document,
        "vector_score": payload.get("vector_score"),
        "bm25_score": payload.get("bm25_score"),
        "lexical_score": payload.get("lexical_score"),
        "metadata_boost": payload.get("metadata_boost"),
        "field_boost": payload.get("field_boost"),
        "score_breakdown": payload.get("score_breakdown", []),
        "final_score": payload.get("final_score"),
    }


def advanced_hybrid_search(
    vectorstore: Chroma,
    query: str,
    where_filter: dict | None,
    top_k: int,
    intent_info: dict[str, Any],
) -> list[dict[str, Any]]:
    """混合检索核心：向量召回 + BM25 召回 + 加权融合 + 缓存。"""

    vectorstore_fingerprint = get_vectorstore_fingerprint()
    cache_key = build_cache_key(
        "hybrid_search",
        vectorstore_fingerprint,
        query,
        where_filter,
        top_k,
        {
            "intent": intent_info.get("intent", ""),
            "focus": intent_info.get("retrieval_focus", ""),
            "majors": intent_info.get("mentioned_majors", []),
            "scope": intent_info.get("mentioned_scope", "unknown"),
        },
    )
    cached = HYBRID_RESULT_CACHE.get(cache_key)
    if cached:
        # 命中缓存时跳过向量检索和 BM25 计算，降低重复问题延迟。
        return [deserialize_hybrid_hit(item) for item in cached]

    query_hints = detect_query_hints(query)
    # 先分别召回两批候选：语义相似的向量候选、关键词精确命中的 BM25 候选。
    vector_results = fetch_documents_with_scores(
        vectorstore, query, where_filter, max(8, top_k * 3)
    )
    bm25_results = bm25_search(query, where_filter, max(8, top_k * 3))

    score_map: dict[str, dict[str, Any]] = {}

    if vector_results:
        # Chroma distance 越小越相似；这里归一化为 0~1 的 vector_score，越大越好。
        max_distance = max(score for _, score in vector_results)
        min_distance = min(score for _, score in vector_results)
        span = max(max_distance - min_distance, 1e-6)
        for document, distance in vector_results:
            signature = document_signature(document)
            score_map[signature] = {
                "document": document,
                "vector_score": 1.0 - ((distance - min_distance) / span),
                "bm25_score": 0.0,
            }

    if bm25_results:
        # BM25 原始分数量纲不同，按本次召回最高分归一化到 0~1。
        max_bm25 = max(score for _, score in bm25_results) or 1.0
        for document, raw_bm25 in bm25_results:
            signature = document_signature(document)
            if signature not in score_map:
                score_map[signature] = {
                    "document": document,
                    "vector_score": 0.0,
                    "bm25_score": 0.0,
                }
            score_map[signature]["bm25_score"] = raw_bm25 / max_bm25

    fused: list[dict[str, Any]] = []
    for signature, item in score_map.items():
        document = item["document"]
        meta_score, meta_reasons = metadata_boost(document, intent_info, query_hints)
        field_score, field_reasons = field_boost(query, document, query_hints)
        lexical_score = lexical_overlap_score(query, document.page_content)

        final_score = (
            0.45 * item["vector_score"]
            + 0.25 * item["bm25_score"]
            + 0.15 * lexical_score
            + meta_score
            + field_score
        )
        # 权重讲解：
        # 0.45 向量语义匹配 + 0.25 BM25 精确关键词 + 0.15 词面重合；
        # meta_score/field_score 是业务加权，负责专业、表格、目录、上传材料等场景。

        fused.append(
            {
                "signature": signature,
                "document": document,
                "vector_score": round(item["vector_score"], 4),
                "bm25_score": round(item["bm25_score"], 4),
                "lexical_score": round(lexical_score, 4),
                "metadata_boost": round(meta_score, 4),
                "field_boost": round(field_score, 4),
                "score_breakdown": meta_reasons + field_reasons,
                "final_score": round(final_score, 4),
            }
        )

    fused.sort(key=lambda item: item["final_score"], reverse=True)
    final_hits = fused[:top_k]
    # 缓存中保存融合后的候选，调试面板能展示每条证据的分数组成。
    HYBRID_RESULT_CACHE.set(cache_key, [serialize_hybrid_hit(item) for item in final_hits])
    return final_hits


@lru_cache(maxsize=1)
def get_reranker():
    """加载本地 BGE reranker 模型，对候选证据做二次排序。"""

    if not RERANKER_MODEL_DIR.exists():
        return None

    tokenizer = AutoTokenizer.from_pretrained(str(RERANKER_MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(RERANKER_MODEL_DIR))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return tokenizer, model, device


def rerank_documents(
    query: str, documents: list[Document], top_n: int, enable_rerank: bool
) -> list[Document]:
    """候选证据重排；开启 rerank 且模型存在时使用深度模型，否则使用词面重合度兜底。"""

    if not documents:
        return documents

    if enable_rerank:
        reranker = get_reranker()
        if reranker is not None:
            tokenizer, model, device = reranker
            pairs = [(query, document.page_content[:512]) for document in documents]
            # reranker 输入是“问题-候选片段”配对，输出越大代表越相关。
            with torch.no_grad():
                batch = tokenizer(
                    pairs,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                    max_length=512,
                ).to(device)
                logits = model(**batch).logits.view(-1).float().cpu().tolist()
            scored = sorted(
                zip(logits, documents, strict=False), key=lambda item: item[0], reverse=True
            )
            return [document for _, document in scored[:top_n]]

    # 没有 reranker 模型或用户关闭 rerank 时，使用轻量词面重合排序兜底。
    scored = sorted(
        documents, key=lambda doc: lexical_overlap_score(query, doc.page_content), reverse=True
    )
    return scored[:top_n]
