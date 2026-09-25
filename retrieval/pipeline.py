"""RAG 检索与生成主流程。

答辩定位：
1. `retrieve_documents`：问题改写、意图识别、多路召回、重排、溯源调试信息。
2. `build_rag_prompt`：约束大模型必须基于知识库证据回答。
3. `get_rag_chain`：把检索结果拼进提示词，并补充参考依据。
"""

from types import SimpleNamespace
from typing import Any

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

from app.core import get_logger
from app.core.simple_llm_factory import create_llm, get_llm_config

from .constants import MAJOR_KEYWORD_MAP
from .formatting import build_debug_payload, extract_sources, format_docs
from .intent import (
    apply_program_scope_filter,
    classify_intent_cached,
    extract_major_filter,
    format_history,
)
from .query_expansion import (
    generate_hyde_document_cached,
    generate_multi_queries_cached,
    rephrase_query_cached,
)
from .search import (
    advanced_hybrid_search,
    bm25_search,
    build_comparison_queries,
    deduplicate_documents,
    detect_query_hints,
    fetch_documents,
    get_vectorstore,
    lexical_overlap_score,
    rerank_documents,
)
from .timing import StageTimer

logger = get_logger(__name__)


def get_llm():
    """加载LLM模型（根据配置自动选择）。

    支持的模型：
    - 公司内网：qwen3-32b
    - DeepSeek：deepseek-chat, deepseek-reasoner
    - MiMo：mimo-7b
    - 通义千问：tongyi-max, tongyi-plus, tongyi-turbo
    - OpenAI：gpt-4o
    - 本地：ollama-qwen2

    配置方式：修改 .env 文件中的 LLM_MODEL
    """
    config = get_llm_config()
    logger.info(f"使用LLM: {config['name']} ({config['model_id']})")
    return create_llm()


def retrieve_documents(
    input_data: dict[str, Any], llm=None, options: dict[str, Any] | None = None
) -> dict[str, Any]:
    """检索主流程：把用户问题转换为可回答的证据列表和调试信息。

    输入：`{"query": 当前问题, "history": 历史对话}` 和前端检索参数。
    输出：最终证据 `documents`、溯源 `sources`、调试信息 `debug`，再交给生成链回答。
    """

    timer = StageTimer()

    options = options or {}
    input_data.get("query", "")

    # 如果没有传入llm，创建一个
    if llm is None:
        llm = get_llm()

    stage_start = timer.stage_start()
    # 第一步：结合历史对话改写问题，解决"它/这个专业"等指代不清的问题。
    rewritten_query = rephrase_query_cached(input_data, llm)
    timer.mark_from("rewrite", stage_start)

    stage_start = timer.stage_start()
    # 第二步：识别查询意图，决定后续更偏向学生手册、培养方案、上传文档还是对比检索。
    intent_info = classify_intent_cached(rewritten_query, llm)
    timer.mark_from("intent", stage_start)

    where_filter = apply_program_scope_filter(
        rewritten_query, extract_major_filter(rewritten_query)
    )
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

    stage_start = timer.stage_start()
    # 第四步：Multi-Query 把一个问题扩展为多个检索问法，提高召回率。
    queries_used = generate_multi_queries_cached(rewritten_query, llm, enable_multi_query)
    timer.mark_from("multi_query", stage_start)

    stage_start = timer.stage_start()
    # 第五步：HyDE 生成"假设答案摘要"，用它参与向量检索，适合语义表达不完全一致的材料。
    hyde_text = generate_hyde_document_cached(rewritten_query, llm, enable_hyde)
    timer.mark_from("hyde", stage_start)

    retrieval_queries = list(queries_used)
    if hyde_text:
        retrieval_queries.append(hyde_text)
    query_hints = detect_query_hints(rewritten_query)

    retrieved_documents: list[Document] = []
    debug_candidates: list[dict[str, Any]] = []

    stage_start = timer.stage_start()
    # 第六步：按扩展问题逐路召回；hybrid 模式会同时融合向量检索和 BM25 关键词检索。
    for candidate_query in retrieval_queries:
        candidate_specs = [(candidate_query, where_filter)]
        if query_hints["is_comparison"] and len(query_hints["mentioned_majors"]) >= 2:
            candidate_specs = build_comparison_queries(
                candidate_query, query_hints["mentioned_majors"]
            )

        for actual_query, actual_filter in candidate_specs:
            if search_type == "hybrid":
                hybrid_hits = advanced_hybrid_search(
                    vectorstore, actual_query, actual_filter, base_k, intent_info
                )
                debug_candidates.extend(hybrid_hits)
                retrieved_documents.extend(hit["document"] for hit in hybrid_hits)
            else:
                docs = fetch_documents(
                    vectorstore, actual_query, actual_filter, search_type, base_k
                )
                retrieved_documents.extend(docs)
                for document in docs:
                    debug_candidates.append(
                        {
                            "document": document,
                            "final_score": round(
                                lexical_overlap_score(actual_query, document.page_content), 4
                            ),
                            "vector_score": None,
                            "bm25_score": None,
                            "lexical_score": round(
                                lexical_overlap_score(actual_query, document.page_content), 4
                            ),
                            "metadata_boost": None,
                            "field_boost": None,
                            "score_breakdown": [f"{search_type} 召回"],
                        }
                    )
    timer.mark_from("retrieve_candidates", stage_start)

    stage_start = timer.stage_start()
    # 第七步：根据意图追加定向召回，避免手册/上传材料/多专业对比这类问题漏掉关键证据。
    if intent_info["retrieval_focus"] == "diverse":
        extra_docs = fetch_documents(
            vectorstore, rewritten_query, where_filter, "similarity", base_k
        )
        retrieved_documents.extend(extra_docs)

    if intent_info["retrieval_focus"] == "handbook":
        retrieved_documents.extend(
            fetch_documents(
                vectorstore, rewritten_query, {"college": {"$eq": "全校通用"}}, "similarity", base_k
            )
        )
    if intent_info["retrieval_focus"] == "uploaded":
        retrieved_documents.extend(
            fetch_documents(
                vectorstore, rewritten_query, {"college": {"$eq": "用户上传"}}, "similarity", base_k
            )
        )

    if query_hints["is_comparison"] and len(query_hints["mentioned_majors"]) >= 2:
        for major_keyword in query_hints["mentioned_majors"][:3]:
            normalized_major = MAJOR_KEYWORD_MAP.get(major_keyword, "")
            if not normalized_major:
                continue
            major_filter = apply_program_scope_filter(
                rewritten_query,
                {"major": {"$eq": normalized_major}},
            )
            targeted_query = f"{major_keyword} 最低毕业学分/学分要求"
            retrieved_documents.extend(
                fetch_documents(
                    vectorstore, targeted_query, major_filter, "similarity", max(4, base_k)
                )
            )
            bm25_hits = bm25_search(targeted_query, major_filter, max(3, base_k // 2))
            retrieved_documents.extend(document for document, _ in bm25_hits)

    timer.mark_from("focus_recall", stage_start)

    stage_start = timer.stage_start()
    # 第八步：去重 + 重排，把多路召回结果收敛为最相关的一组证据。
    retrieved_documents = deduplicate_documents(retrieved_documents)
    if enable_rerank and retrieved_documents:
        # rerank_documents(query, documents, top_n, enable_rerank)：top_n 即最终保留条数。
        retrieved_documents = rerank_documents(
            rewritten_query, retrieved_documents, requested_k, True
        )
    else:
        retrieved_documents = retrieved_documents[:requested_k]
    timer.mark_from("rerank", stage_start)

    sources = extract_sources(retrieved_documents)
    debug_payload = build_debug_payload(
        query=input_data.get("query", ""),
        rewritten_query=rewritten_query,
        intent_info=intent_info,
        where_filter=where_filter,
        queries_used=queries_used,
        hyde_text=hyde_text,
        search_type=search_type,
        top_candidates=debug_candidates,
    )

    return {
        "documents": retrieved_documents,
        "sources": sources,
        "debug": debug_payload,
    }


def build_rag_prompt() -> PromptTemplate:
    """构造提示词模板，强制模型只基于给定材料回答，并在不确定时说明。"""

    template = (
        "你是华北水利水电大学的学业问答助手。请严格根据下面的【参考材料】回答问题。\n"
        "- 如果材料不足以回答，请明确说明“根据现有材料无法确定”，并给出下一步建议。\n"
        "- 如果问题涉及具体数字、学分、时间，请务必引用原文出处编号。\n"
        "- 回答要简洁、分点、便于学生阅读。\n\n"
        "【对话历史】\n{history}\n\n"
        "【参考材料】\n{context}\n\n"
        "【用户问题】\n{query}\n\n"
        "请先给出简要回答，再给出 1-3 条关键依据编号。"
    )
    return PromptTemplate(
        input_variables=["history", "context", "query"],
        template=template,
    )


def is_openai_chat_client(llm: Any) -> bool:
    """判断是否为 openai 兼容的原生 client（默认 provider 返回的就是它）。"""

    completions = getattr(getattr(llm, "chat", None), "completions", None)
    return callable(getattr(completions, "create", None))


def resolve_model_name(llm: Any) -> str:
    """client 自带模型名优先，否则回落到当前 LLM 配置。"""

    for attribute in ("model", "model_name"):
        name = getattr(llm, attribute, None)
        if isinstance(name, str) and name:
            return name
    return str(get_llm_config().get("model", ""))


def complete_with_openai(llm: Any, prompt_text: str) -> str:
    """用原生 client 做一次非流式生成。"""

    response = llm.chat.completions.create(
        model=resolve_model_name(llm),
        messages=[{"role": "user", "content": prompt_text}],
    )
    return response.choices[0].message.content or ""


def stream_with_openai(llm: Any, prompt_text: str):
    """用原生 client 逐 token 产出增量，保留前端的打字机式流式显示。"""

    stream = llm.chat.completions.create(
        model=resolve_model_name(llm),
        messages=[{"role": "user", "content": prompt_text}],
        stream=True,
    )
    for event in stream:
        choices = getattr(event, "choices", None) or []
        if not choices:
            continue
        delta = getattr(choices[0].delta, "content", None)
        if delta:
            yield delta


def get_rag_chain(retrieve_result: dict[str, Any], llm=None):
    """把检索证据、历史对话、用户问题和提示词串成可调用的生成链。"""

    if llm is None:
        llm = get_llm()

    prompt = build_rag_prompt()
    use_openai_client = is_openai_chat_client(llm)
    # llm 可能是 langchain Runnable（通义等），也可能是 openai 兼容的原生 client
    # （默认 provider openai_compatible 走这条，无法参与 LCEL 管道）。
    chain = None
    if not use_openai_client:
        try:
            chain = prompt | llm | StrOutputParser()
        except Exception:
            chain = None

    def _render(input_data: dict[str, Any]) -> str:
        return prompt.format(
            context=format_docs(retrieve_result["documents"]),
            history=format_history(input_data.get("history", [])),
            query=input_data.get("query", ""),
        )

    def _invoke(input_data: dict[str, Any]) -> str:
        if chain is not None:
            return chain.invoke(
                {
                    "context": format_docs(retrieve_result["documents"]),
                    "history": format_history(input_data.get("history", [])),
                    "query": input_data.get("query", ""),
                }
            )
        if use_openai_client:
            return complete_with_openai(llm, _render(input_data))
        raise ValueError("LLM 不是 langchain Runnable，生成链路不可用（由上层 fallback 接管）。")

    async def _astream(input_data: dict[str, Any]):
        if chain is not None:
            yield _invoke(input_data)
            return
        if use_openai_client:
            for delta in stream_with_openai(llm, _render(input_data)):
                yield delta
            return
        raise ValueError("LLM 不是 langchain Runnable，生成链路不可用（由上层 fallback 接管）。")

    # 用实例属性承载两个函数：若挂到动态类上会被描述符协议当作绑定方法，
    # 调用期会多注入一个 self，导致 invoke/astream 直接抛 TypeError 而恒走兜底文案。
    return SimpleNamespace(invoke=_invoke, astream=_astream)
