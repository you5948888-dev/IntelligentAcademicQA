"""RAG 检索与生成主流程。

答辩定位：
1. `retrieve_documents`：问题改写、意图识别、多路召回、重排、溯源调试信息。
2. `build_rag_prompt`：约束大模型必须基于知识库证据回答。
3. `get_rag_chain`：把检索结果拼进提示词，并补充参考依据。
"""

import os
import re
from typing import Any

from dotenv import load_dotenv
from langchain_community.llms.tongyi import Tongyi
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

from .cache_manager import get_retrieval_cache_stats
from .constants import MAJOR_KEYWORD_MAP
from .formatting import build_debug_payload, build_source_summary, extract_sources, format_docs
from .intent import apply_program_scope_filter, classify_intent_cached, extract_major_filter, format_history
from .query_expansion import (
    generate_hyde_document_cached,
    generate_multi_queries_cached,
    rephrase_query_cached,
)
from .search import (
    advanced_hybrid_search,
    balanced_comparison_selection,
    bm25_search,
    build_comparison_queries,
    deduplicate_documents,
    detect_query_hints,
    document_signature,
    fetch_documents,
    get_vectorstore,
    lexical_overlap_score,
    rerank_documents,
)
from .timing import StageTimer


def get_llm() -> Tongyi:
    """加载通义千问模型，用于问题改写、意图分类、HyDE 和最终回答。"""

    load_dotenv()
    api_key = os.getenv("TONGYI_API_KEY")
    return Tongyi(model="qwen-turbo", api_key=api_key)

def retrieve_documents(input_data: dict[str, Any], llm: Tongyi, options: dict[str, Any] | None = None) -> dict[str, Any]:
    """检索主流程：把用户问题转换为可回答的证据列表和调试信息。

    输入：`{"query": 当前问题, "history": 历史对话}` 和前端检索参数。
    输出：最终证据 `documents`、溯源 `sources`、调试信息 `debug`，再交给生成链回答。
    """

    timer = StageTimer()

    options = options or {}
    query = input_data.get("query", "")

    stage_start = timer.stage_start()
    # 第一步：结合历史对话改写问题，解决“它/这个专业”等指代不清的问题。
    rewritten_query = rephrase_query_cached(input_data, llm)
    timer.mark_from("rewrite", stage_start)

    stage_start = timer.stage_start()
    # 第二步：识别查询意图，决定后续更偏向学生手册、培养方案、上传文档还是对比检索。
    intent_info = classify_intent_cached(rewritten_query, llm)
    timer.mark_from("intent", stage_start)

    where_filter = apply_program_scope_filter(rewritten_query, extract_major_filter(rewritten_query))
    stage_start = timer.stage_start()
    # 第三步：连接 Chroma 向量库；where_filter 会限制专业、全校通用或用户上传范围。
    vectorstore = get_vectorstore()
    timer.mark_from("vectorstore_prepare", stage_start)

    requested_k = int(options.get("top_k", 6) or 6)
    base_k = max(4, min(requested_k, 12))
    search_type = options.get("search_type", "hybrid")
    enable_multi_query = bool(options.get("multi_query", True))
    enable_hyde = bool(options.get("hyde", True))
    enable_rerank = bool(options.get("rerank", True))
    # 参数讲解：
    # requested_k 是最终交给模型的证据数量；base_k 是每一路召回的基础数量。
    # 多路召回先多拿一些候选，最后统一去重和重排。

    stage_start = timer.stage_start()
    # 第四步：Multi-Query 把一个问题扩展成多个检索问法，提高召回率。
    queries_used = generate_multi_queries_cached(rewritten_query, llm, enable_multi_query)
    timer.mark_from("multi_query", stage_start)

    stage_start = timer.stage_start()
    # 第五步：HyDE 生成“假设答案摘要”，用它参与向量检索，适合语义表达不完全一致的材料。
    hyde_text = generate_hyde_document_cached(rewritten_query, llm, enable_hyde)
    timer.mark_from("hyde", stage_start)

    retrieval_queries = list(queries_used)
    if hyde_text:
        retrieval_queries.append(hyde_text)
    query_hints = detect_query_hints(rewritten_query)
    # query_hints 是纯规则特征，比如是否问学分、是否多专业对比、是否问页码。
    # 这些特征不会直接生成答案，只影响召回和排序。

    retrieved_documents: list[Document] = []
    debug_candidates: list[dict[str, Any]] = []

    stage_start = timer.stage_start()
    # 第六步：按扩展问题逐个召回；hybrid 模式会同时融合向量检索和 BM25 关键词检索。
    for candidate_query in retrieval_queries:
        candidate_specs = [(candidate_query, where_filter)]
        if query_hints["is_comparison"] and len(query_hints["mentioned_majors"]) >= 2:
            candidate_specs = build_comparison_queries(candidate_query, query_hints["mentioned_majors"])

        for actual_query, actual_filter in candidate_specs:
            if search_type == "hybrid":
                # hybrid 是本系统的主要检索策略：向量召回负责语义，BM25 负责关键词，后面再融合打分。
                hybrid_hits = advanced_hybrid_search(vectorstore, actual_query, actual_filter, base_k, intent_info)
                debug_candidates.extend(hybrid_hits)
                retrieved_documents.extend(hit["document"] for hit in hybrid_hits)
            else:
                # 非 hybrid 用于调试对照：可以观察纯 similarity/mmr 与混合检索的差异。
                docs = fetch_documents(vectorstore, actual_query, actual_filter, search_type, base_k)
                retrieved_documents.extend(docs)
                for document in docs:
                    debug_candidates.append(
                        {
                            "document": document,
                            "final_score": round(lexical_overlap_score(actual_query, document.page_content), 4),
                            "vector_score": None,
                            "bm25_score": None,
                            "lexical_score": round(lexical_overlap_score(actual_query, document.page_content), 4),
                            "metadata_boost": None,
                            "field_boost": None,
                            "score_breakdown": [f"{search_type} 召回"],
                        }
                    )
    timer.mark_from("retrieve_candidates", stage_start)

    stage_start = timer.stage_start()
    # 第七步：根据意图追加定向召回，避免手册/上传材料/多专业对比这类问题漏掉关键证据。
    if intent_info["retrieval_focus"] == "diverse":
        extra_docs = fetch_documents(vectorstore, rewritten_query, where_filter, "similarity", base_k)
        retrieved_documents.extend(extra_docs)

    if intent_info["retrieval_focus"] == "handbook":
        retrieved_documents.extend(
            fetch_documents(vectorstore, rewritten_query, {"college": {"$eq": "全校通用"}}, "similarity", base_k)
        )
    if intent_info["retrieval_focus"] == "uploaded":
        retrieved_documents.extend(
            fetch_documents(vectorstore, rewritten_query, {"college": {"$eq": "用户上传"}}, "similarity", base_k)
        )
    # 对比类问题补充“学制/学位/学分”定向召回，降低某一专业关键信息缺失概率。
    if query_hints["is_comparison"] and len(query_hints["mentioned_majors"]) >= 2:
        for major_keyword in query_hints["mentioned_majors"][:3]:
            normalized_major = MAJOR_KEYWORD_MAP.get(major_keyword, "")
            if not normalized_major:
                continue
            major_filter = apply_program_scope_filter(
                rewritten_query,
                {"major": {"$eq": normalized_major}},
            )
            targeted_query = f"{major_keyword} 最低毕业学分 学分要求"
            retrieved_documents.extend(
                fetch_documents(vectorstore, targeted_query, major_filter, "similarity", max(4, base_k))
            )
            bm25_hits = bm25_search(targeted_query, major_filter, max(3, base_k // 2))
            retrieved_documents.extend(document for document, _ in bm25_hits)

    timer.mark_from("focus_recall", stage_start)

    stage_start = timer.stage_start()
    # 第八步：去重、重排，并按 top_k 选出最终交给大模型的证据。
    deduped = deduplicate_documents(retrieved_documents)
    reranked = rerank_documents(rewritten_query, deduped, requested_k, enable_rerank)
    if query_hints["is_comparison"] and len(query_hints["mentioned_majors"]) >= 2:
        reranked = balanced_comparison_selection(reranked, query_hints["mentioned_majors"], requested_k)

    # 对比类问题保证各专业至少保留一条“学分/学制/学位”相关证据，降低关键信息被重排挤掉的概率。
    if query_hints["is_comparison"] and len(query_hints["mentioned_majors"]) >= 2:
        credit_hint_pattern = re.compile(r"\d{2,3}(?:\.\d+)?\s*学分")
        enforced_docs: list[Document] = list(reranked)

        for major_keyword in query_hints["mentioned_majors"][:3]:
            major_name = MAJOR_KEYWORD_MAP.get(major_keyword, "")
            if not major_name:
                continue

            already_has_major_credit = any(
                (major_name in str(doc.metadata.get("major", "")))
                and bool(credit_hint_pattern.search(str(doc.page_content or "")))
                for doc in enforced_docs
            )
            if already_has_major_credit:
                continue

            candidate_doc = next(
                (
                    doc
                    for doc in deduped
                    if (major_name in str(doc.metadata.get("major", "")))
                    and bool(credit_hint_pattern.search(str(doc.page_content or "")))
                ),
                None,
            )
            if candidate_doc is None:
                continue

            # 若已满 top_k，替换掉尾部一个“非目标专业”的文档；否则直接追加。
            if len(enforced_docs) >= requested_k:
                replaced = False
                for index in range(len(enforced_docs) - 1, -1, -1):
                    tail_doc = enforced_docs[index]
                    tail_major = str(tail_doc.metadata.get("major", ""))
                    if all(MAJOR_KEYWORD_MAP.get(mk, "") not in tail_major for mk in query_hints["mentioned_majors"][:3]):
                        enforced_docs[index] = candidate_doc
                        replaced = True
                        break
                if not replaced:
                    enforced_docs[-1] = candidate_doc
            else:
                enforced_docs.append(candidate_doc)

        # 再次去重并截断，确保顺序稳定且数量不超过 top_k。
        reranked = deduplicate_documents(enforced_docs)[:requested_k]

    # 当最终排序结果为空，但前面已有候选命中时，用候选结果兜底生成来源，
    # 避免前端“查看溯源”只看到“无命中文档”。
    if not reranked and debug_candidates:
        fallback_docs: list[Document] = []
        seen_fallback: set[str] = set()
        for item in sorted(debug_candidates, key=lambda row: row.get("final_score") or 0, reverse=True):
            document = item.get("document")
            if document is None:
                continue
            signature = document_signature(document)
            if signature in seen_fallback:
                continue
            seen_fallback.add(signature)
            fallback_docs.append(document)
            if len(fallback_docs) >= requested_k:
                break
        reranked = fallback_docs
    timer.mark_from("rerank_and_select", stage_start)

    selected_signatures = {document_signature(document) for document in reranked}
    filtered_debug = []
    seen_debug = set()
    # 调试面板只展示最终入选证据对应的候选分数，避免前端看到大量未采用片段。
    for item in sorted(debug_candidates, key=lambda row: row.get("final_score") or 0, reverse=True):
        signature = document_signature(item["document"])
        if signature not in selected_signatures or signature in seen_debug:
            continue
        seen_debug.add(signature)
        filtered_debug.append(item)

    timings_ms = timer.finalize()

    result = {
        # result 的结构就是后续生成、前端溯源、调试面板共同使用的数据协议。
        "query": query,
        "rewritten_query": rewritten_query,
        "intent": intent_info,
        "queries_used": queries_used,
        "hyde_document": hyde_text,
        "documents": reranked,
        "sources": extract_sources(reranked),
        "debug": build_debug_payload(
            query=query,
            rewritten_query=rewritten_query,
            intent_info=intent_info,
            where_filter=where_filter,
            queries_used=queries_used,
            hyde_text=hyde_text,
            search_type=search_type,
            top_candidates=filtered_debug,
        ),
        "options": {
            "search_type": search_type,
            "top_k": requested_k,
            "multi_query": enable_multi_query,
            "hyde": enable_hyde,
            "rerank": enable_rerank,
        },
    }
    result["debug"]["timings_ms"] = timings_ms
    result["debug"]["cache_stats"] = get_retrieval_cache_stats()
    return result

def build_rag_prompt() -> PromptTemplate:
    """最终回答提示词：强调只基于证据回答、数值必须引用、证据不足要说明。"""

    return PromptTemplate(
        input_variables=["context", "history", "query", "intent", "rewritten_query"],
        template="""你是一个高校智能学业问答助手。请严格基于提供的知识库证据回答，不得编造。

回答要求：
1. 当前识别意图：{intent}。请按意图组织答案。
2. 如果问题询问学分、学时、条件、占比等数值，必须引用具体数字。
3. 如果证据不足，请明确说“根据现有资料，我无法准确回答这个问题”。
4. 回答尽量结构化、清晰，必要时分点。
5. 最后单独添加一行“参考检索问题：{rewritten_query}”。
6. 最后再单独添加一行“参考依据：来源1；来源2；...”。

历史对话：
{history}

知识库证据：
{context}

用户问题：{query}

回答：""",
    )

def build_credit_evidence_note(query: str, documents: list[Document]) -> str:
    """对多专业学分对比问题补充数值摘要，防止生成阶段漏写关键学分。"""

    # 仅在对比/毕业学分相关问题中补充该段，避免污染其他问答。
    if not any(token in query for token in ["学分", "毕业", "区别", "对比", "比较"]):
        return ""

    query_majors = [keyword for keyword in MAJOR_KEYWORD_MAP.keys() if keyword in query]
    if len(query_majors) < 2:
        return ""

    credit_pattern = re.compile(r"(\\d{2,3}(?:\\.\\d+)?)\\s*学分")
    major_credit_map: dict[str, set[str]] = {major: set() for major in query_majors}

    for document in documents:
        major_text = f"{document.metadata.get('major', '')} {document.metadata.get('source_file', '')}"
        content = str(document.page_content or "")
        found_credits = [match.group(1) for match in credit_pattern.finditer(content)]
        if not found_credits:
            continue
        for query_major in query_majors:
            if query_major in major_text:
                major_credit_map[query_major].update(found_credits)

    lines: list[str] = []
    for query_major in query_majors:
        values = sorted(major_credit_map.get(query_major, set()), key=lambda item: float(item))
        if not values:
            continue
        lines.append(f"{query_major}：{', '.join(values)} 学分")

    if not lines:
        return ""

    return "补充（来自溯源证据的学分信息）：\\n" + "\\n".join(lines)


def get_rag_chain(retrieve_result: dict[str, Any], llm: Tongyi):
    """把检索证据、历史对话、用户问题和提示词串成 LangChain 调用链。"""

    prompt = build_rag_prompt()
    documents = retrieve_result["documents"]
    credit_note = build_credit_evidence_note(retrieve_result.get("query", ""), documents)

    def append_sources(answer: str) -> str:
        """兜底补充来源，保证回答末尾能看到参考依据。"""

        enriched_answer = answer
        if credit_note and credit_note not in enriched_answer:
            enriched_answer = f"{enriched_answer}\n\n{credit_note}"
        if "参考依据：" in enriched_answer:
            return enriched_answer
        return (
            f"{enriched_answer}\n"
            f"参考检索问题：{retrieve_result['rewritten_query']}\n"
            f"参考依据：{build_source_summary(documents)}"
        )

    return (
        # LangChain Runnable 写法：左侧字典负责准备 prompt 变量，随后依次进入 prompt、llm、解析器和后处理函数。
        {
            "context": lambda _: format_docs(documents),
            "history": lambda x: format_history(x.get("history", [])),
            "query": lambda x: x.get("query", ""),
            "intent": lambda _: retrieve_result["intent"]["intent_label"],
            "rewritten_query": lambda _: retrieve_result["rewritten_query"],
        }
        | prompt
        | llm
        | StrOutputParser()
        | append_sources
    )
