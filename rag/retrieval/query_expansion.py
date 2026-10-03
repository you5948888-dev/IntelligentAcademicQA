"""查询改写与扩展。

答辩定位：
- `rephrase_query_cached`：结合历史对话，把追问改成完整检索问题。
- `generate_multi_queries_cached`：生成多种问法，提高召回率。
- `generate_hyde_document_cached`：生成假设性答案参与向量检索，提高语义匹配。
"""

from typing import Any

from langchain_community.llms.tongyi import Tongyi
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

from .cache_manager import HYDE_CACHE, MULTI_QUERY_CACHE, QUERY_REWRITE_CACHE, build_cache_key
from .intent import format_history, normalize_query


def rephrase_query(input_data: dict[str, Any], llm: Tongyi) -> str:
    """将当前问题结合历史上下文改写成适合知识库检索的一句话。"""

    prompt = PromptTemplate.from_template(
        """请结合历史对话，把用户最新问题改写成适合知识库检索的一句话。
要求：
1. 只输出改写后的问题。
2. 如果原问题已经足够清晰，直接输出原问题。
3. 不要回答问题。

历史对话：
{history}

用户问题：{query}"""
    )
    try:
        chain = (
            {
                "history": lambda x: format_history(x.get("history", [])),
                "query": lambda x: x.get("query", ""),
            }
            | prompt
            | llm
            | StrOutputParser()
        )
        return normalize_query(chain.invoke(input_data))
    except Exception as exc:
        print(f"[rephrase fallback] {exc}")
        return normalize_query(input_data.get("query", ""))


def rephrase_query_cached(input_data: dict[str, Any], llm: Tongyi) -> str:
    """带缓存的问题改写。

    缓存键会包含最近历史，因为同一句“它的学分呢”在不同会话中含义不同。
    """

    history = input_data.get("history", []) or []
    history_fingerprint = format_history(history[-8:]) if history else ""
    cache_key = build_cache_key("rewrite", input_data.get("query", ""), history_fingerprint)
    cached = QUERY_REWRITE_CACHE.get(cache_key)
    if cached:
        return str(cached)
    rewritten = rephrase_query(input_data, llm)
    QUERY_REWRITE_CACHE.set(cache_key, rewritten)
    return rewritten


def generate_multi_queries(query: str, llm: Tongyi | None, enable_multi_query: bool) -> list[str]:
    """生成多个检索问法；先用规则扩展，再可选调用 LLM 补充。"""

    queries = [normalize_query(query)]
    heuristic_queries = [
        # 规则扩展覆盖常见问法：学分/课程学分、毕业要求/毕业条件、依据来源。
        query.replace("学分", "课程学分"),
        query.replace("毕业要求", "毕业条件"),
        f"{query} 的依据是什么",
    ]

    for candidate in heuristic_queries:
        candidate = normalize_query(candidate)
        if candidate and candidate not in queries:
            queries.append(candidate)

    if enable_multi_query and llm is not None:
        # LLM 扩展负责补充简称、全称、条件描述，提升召回覆盖面。
        prompt = PromptTemplate.from_template(
            """请将用户问题改写为 3 个适合检索知识库的中文问法。
要求：
1. 保留原意，不要回答问题。
2. 每行一个问法。
3. 尽量覆盖简称、全称、条件描述。

用户问题：{query}"""
        )
        try:
            chain = prompt | llm | StrOutputParser()
            result = chain.invoke({"query": query})
            for line in result.splitlines():
                candidate = normalize_query(line.lstrip("-1234567890. "))
                if candidate and candidate not in queries:
                    queries.append(candidate)
        except Exception as exc:
            print(f"[multi-query fallback] {exc}")

    return queries[:4]


def generate_multi_queries_cached(
    query: str, llm: Tongyi | None, enable_multi_query: bool
) -> list[str]:
    """带缓存的 Multi-Query 入口，避免同一问题重复调用 LLM。"""

    cache_key = build_cache_key("multi_query", query, enable_multi_query)
    cached = MULTI_QUERY_CACHE.get(cache_key)
    if cached:
        return [str(item) for item in cached]
    queries = generate_multi_queries(query, llm, enable_multi_query)
    MULTI_QUERY_CACHE.set(cache_key, queries)
    return queries


def generate_hyde_document(query: str, llm: Tongyi | None, enable_hyde: bool) -> str | None:
    """HyDE：先生成一段可能答案摘要，再用摘要去做语义检索。"""

    if not enable_hyde or llm is None:
        return None

    prompt = PromptTemplate.from_template(
        """请基于用户问题，生成一段适合向量检索的假设性答案摘要。
要求：
1. 只输出可能出现在培养方案或学生手册中的事实性描述。
2. 不要出现“假设”“可能”“我认为”等措辞。
3. 控制在 120 字以内。

用户问题：{query}"""
    )
    try:
        chain = prompt | llm | StrOutputParser()
        return normalize_query(chain.invoke({"query": query}))
    except Exception as exc:
        print(f"[HyDE fallback] {exc}")
        return None


def generate_hyde_document_cached(query: str, llm: Tongyi | None, enable_hyde: bool) -> str | None:
    """带缓存的 HyDE 入口；关闭开关时直接返回 None。"""

    if not enable_hyde:
        return None
    cache_key = build_cache_key("hyde", query, enable_hyde)
    cached = HYDE_CACHE.get(cache_key)
    if cached is not None:
        return str(cached) if cached else None
    hyde_text = generate_hyde_document(query, llm, enable_hyde)
    HYDE_CACHE.set(cache_key, hyde_text or "")
    return hyde_text
