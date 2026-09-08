"""检索结果格式化。

答辩定位：
- `format_docs`：把 Document 转成提示词里的“知识库证据”。
- `extract_sources`：把证据转成前端溯源列表。
- `build_debug_payload`：把检索过程中的分数、过滤条件和耗时返回给调试面板。
"""

from typing import Any

from langchain_core.documents import Document


def format_docs(documents: list[Document]) -> str:
    """构造最终提示词中的证据上下文。"""

    blocks = []
    for index, document in enumerate(
        (d for d in documents if len(d.page_content.strip()) >= 20), start=1
    ):
        content = document.page_content.strip()

        # 这些元数据来自 indexing.enrich_documents，是回答后可追溯到原文的关键。
        college = document.metadata.get("college", "未知学院")
        major = document.metadata.get("major", "未知专业")
        source = document.metadata.get("source_file", "未知文件")
        page = document.metadata.get("page", document.metadata.get("page_number", ""))
        doc_type = document.metadata.get("doc_type", "text")
        label = "表格证据" if doc_type == "table" else "文本证据"
        # 每条证据带编号、来源、页码、类型和内容，模型回答时可以明确引用。
        blocks.append(
            "\n".join(
                [
                    f"【证据 {index}】",
                    f"来源：{college} - {major}（{source}）",
                    f"页码：{page}",
                    f"类型：{label}",
                    f"内容：{content}",
                ]
            )
        )
    return "\n\n".join(blocks)


def extract_sources(documents: list[Document]) -> list[dict[str, Any]]:
    """提取前端“查看来源/原文预览”需要的结构化来源信息。

    同一知识块若切出多个 chunk 进入 top-k，其 (college, major, source_file, page) 会重复，
    导致溯源列表出现同源噪音。这里按定位键去重、保留首个命中，让“查看来源”更聚焦。
    """

    seen: set[tuple[str, str, str, str, str]] = set()
    sources: list[dict[str, Any]] = []
    for document in documents:
        college = document.metadata.get("college", "")
        major = document.metadata.get("major", "")
        source_file = document.metadata.get("source_file", "")
        page = str(document.metadata.get("page", document.metadata.get("page_number", "")))
        doc_type = document.metadata.get("doc_type", "text")
        key = (college, major, source_file, page, doc_type)
        if key in seen:
            continue
        seen.add(key)
        sources.append(
            {
                "college": college,
                "major": major,
                "source_file": source_file,
                "file_path": document.metadata.get("file_path", ""),
                "page": page,
                "doc_type": doc_type,
                "snippet": document.page_content[:160].replace("\n", " "),
            }
        )
    return sources


def build_source_summary(documents: list[Document]) -> str:
    """生成答案末尾的简短“参考依据”。"""

    seen = set()
    result = []
    for document in documents:
        source = f"{document.metadata.get('college', '')}-{document.metadata.get('major', '')}（{document.metadata.get('source_file', '')}）"
        if source in seen:
            continue
        seen.add(source)
        result.append(source)
    return "；".join(result) if result else "无"


def build_debug_payload(
    query: str,
    rewritten_query: str,
    intent_info: dict[str, Any],
    where_filter: dict | None,
    queries_used: list[str],
    hyde_text: str | None,
    search_type: str,
    top_candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    """构造调试信息，便于答辩时解释为什么检索到了这些片段。"""

    debug_hits = []
    for item in top_candidates[:8]:
        document = item["document"]
        # debug_hits 直接对应调试页上的候选卡片，方便讲解每条证据为什么入选。
        debug_hits.append(
            {
                "source_file": document.metadata.get("source_file", ""),
                "college": document.metadata.get("college", ""),
                "major": document.metadata.get("major", ""),
                "page": document.metadata.get("page", document.metadata.get("page_number", "")),
                "doc_type": document.metadata.get("doc_type", "text"),
                "final_score": item.get("final_score"),
                "vector_score": item.get("vector_score"),
                "bm25_score": item.get("bm25_score"),
                "lexical_score": item.get("lexical_score"),
                "metadata_boost": item.get("metadata_boost"),
                "field_boost": item.get("field_boost"),
                "score_breakdown": item.get("score_breakdown", []),
                "snippet": document.page_content[:140].replace("\n", " "),
            }
        )

    return {
        # 前端调试页会读取这些字段展示：原问题、改写问题、意图、过滤条件、扩展问题和候选分数。
        "original_query": query,
        "rewritten_query": rewritten_query,
        "intent": intent_info,
        "where_filter": where_filter,
        "queries_used": queries_used,
        "hyde_document": hyde_text,
        "search_type": search_type,
        "hybrid_hits": debug_hits,
    }
