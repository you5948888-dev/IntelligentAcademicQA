"""意图识别与检索范围过滤。

答辩定位：
- `extract_major_filter`：把“人工智能/学生手册/上传文档”等关键词转成 Chroma 过滤条件。
- `classify_intent_cached`：优先让 LLM 分类，失败时用规则兜底。
- `apply_program_scope_filter`：普通本科默认排除专升本，避免同名专业串库。
"""

import json
import re
from typing import Any

from langchain_community.llms.tongyi import Tongyi
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

from .cache_manager import INTENT_CACHE, build_cache_key
from .constants import (
    COMMON_KEYWORDS,
    COMPARISON_KEYWORDS,
    COURSE_KEYWORDS,
    INTENT_LABELS,
    MAJOR_KEYWORD_MAP,
    UPLOAD_KEYWORDS,
    ZHUANSHENGBEN_KEYWORDS,
)


def normalize_query(text: str) -> str:
    """统一压缩空白，避免同义问题因空格差异产生不同缓存键。"""

    return re.sub(r"\s+", " ", str(text or "")).strip()


def format_history(history: list[dict[str, Any]], max_turns: int = 4) -> str:
    """只保留最近若干轮历史，既能处理追问，又避免 prompt 过长。"""

    if len(history) > 2 * max_turns:
        history = history[-2 * max_turns :]
    return "\n".join(f"{item['role']}：{item['content']}" for item in history)


def extract_major_filter(query: str) -> dict | None:
    """从用户问题中提取专业、全校通用或上传文件范围。"""

    for keyword in ZHUANSHENGBEN_KEYWORDS:
        # 专升本优先判断，因为它会影响本科/专升本材料是否串库。
        if keyword in query:
            return {"college": {"$eq": "专升本"}}

    for keyword in COMMON_KEYWORDS:
        if keyword in query:
            return {"college": {"$eq": "全校通用"}}

    for keyword in sorted(MAJOR_KEYWORD_MAP.keys(), key=len, reverse=True):
        # 按关键词长度倒序，避免“计算机”先于“计算机科学与技术”命中。
        if keyword in query:
            return {"major": {"$eq": MAJOR_KEYWORD_MAP[keyword]}}

    if any(keyword in query for keyword in UPLOAD_KEYWORDS):
        return {"college": {"$eq": "用户上传"}}

    return None


def merge_where_filters(*filters: dict | None) -> dict | None:
    """合并多个 Chroma where 过滤条件。"""

    valid_filters = [item for item in filters if item]
    if not valid_filters:
        return None
    if len(valid_filters) == 1:
        return valid_filters[0]
    return {"$and": valid_filters}


def apply_program_scope_filter(query: str, where_filter: dict | None) -> dict | None:
    """补充本科/专升本范围约束，减少检索到错误学制材料的概率。"""

    query_mentions_zhuanshengben = any(keyword in query for keyword in ZHUANSHENGBEN_KEYWORDS)

    if query_mentions_zhuanshengben:
        return merge_where_filters(where_filter, {"college": {"$eq": "专升本"}})

    # 默认普通本科查询排除专升本培养方案，避免同专业不同学制串库
    return merge_where_filters(where_filter, {"college": {"$ne": "专升本"}})


def find_mentioned_majors(query: str) -> list[str]:
    """找出问题中提到的所有专业，用于对比题平衡召回。"""

    matched = []
    for keyword in sorted(MAJOR_KEYWORD_MAP.keys(), key=len, reverse=True):
        if keyword in query and keyword not in matched:
            matched.append(keyword)
    # 去掉被更长的已命中关键词覆盖的词（如“计算机”被子串“计算机科学与技术”覆盖），
    # 避免对比题把同一专业的不同写法当成两个独立专业召回。
    longest_only = []
    for keyword in matched:
        if not any(keyword in other and keyword != other for other in matched):
            longest_only.append(keyword)
    return longest_only


def classify_intent(query: str) -> dict[str, Any]:
    """规则版意图分类，作为 LLM 分类失败时的稳定兜底。"""

    intent = "general_qa"
    retrieval_focus = "balanced"

    if any(keyword in query for keyword in COMMON_KEYWORDS):
        # 学生手册、奖助学金、学籍等问题更偏向全校通用材料。
        intent = "policy_lookup"
        retrieval_focus = "handbook"
    elif any(keyword in query for keyword in COURSE_KEYWORDS):
        # 学分、课程、毕业要求等问题更偏向专业培养方案。
        intent = "curriculum_lookup"
        retrieval_focus = "major"
    elif any(keyword in query for keyword in COMPARISON_KEYWORDS):
        # 对比题需要更分散的召回，避免只回答其中一个专业。
        intent = "comparison"
        retrieval_focus = "diverse"
    elif any(keyword in query for keyword in UPLOAD_KEYWORDS):
        intent = "uploaded_doc_qa"
        retrieval_focus = "uploaded"

    return {
        "intent": intent,
        "intent_label": INTENT_LABELS[intent],
        "retrieval_focus": retrieval_focus,
        "requires_precise_match": any(
            token in query for token in ["多少", "几", "占比", "要求", "条件"]
        ),
        "mentioned_major": next((major for major in MAJOR_KEYWORD_MAP if major in query), ""),
        "mentioned_majors": find_mentioned_majors(query),
        "mentioned_scope": "unknown",
        "reason": "规则关键词识别",
        "classifier": "heuristic",
    }


def extract_json_block(text: str) -> dict[str, Any] | None:
    """从 LLM 输出中提取 JSON；即使模型带了少量解释文字也尽量兼容。"""

    try:
        return json.loads(text)
    except Exception:
        pass

    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        return None

    try:
        return json.loads(match.group(0))
    except Exception:
        return None


def classify_intent_with_llm(query: str, llm: Tongyi | None) -> dict[str, Any] | None:
    """提示词版意图分类：让大模型输出结构化 JSON，便于后续路由。"""

    if llm is None:
        return None

    prompt = PromptTemplate.from_template(
        """你是高校知识库路由器，请根据用户问题做意图分类，并输出 JSON。
可选 intent：
- policy_lookup
- curriculum_lookup
- comparison
- uploaded_doc_qa
- general_qa

可选 retrieval_focus：
- handbook
- major
- diverse
- uploaded
- balanced

输出要求：
1. 只输出 JSON。
2. JSON 必须包含 intent, retrieval_focus, requires_precise_match, mentioned_major, mentioned_scope, reason。
3. mentioned_scope 可选值：common, zhuanshengben, uploaded, normal, unknown。

用户问题：{query}"""
    )
    try:
        chain = prompt | llm | StrOutputParser()
        parsed = extract_json_block(chain.invoke({"query": query}))
        if not parsed:
            return None

        intent = parsed.get("intent", "general_qa")
        retrieval_focus = parsed.get("retrieval_focus", "balanced")
        if intent not in INTENT_LABELS:
            intent = "general_qa"
        if retrieval_focus not in {"handbook", "major", "diverse", "uploaded", "balanced"}:
            retrieval_focus = "balanced"
        # 对 LLM 输出做白名单校验，避免异常分类值影响检索流程。

        return {
            "intent": intent,
            "intent_label": INTENT_LABELS[intent],
            "retrieval_focus": retrieval_focus,
            "requires_precise_match": bool(parsed.get("requires_precise_match", False)),
            "mentioned_major": str(parsed.get("mentioned_major", "") or ""),
            "mentioned_majors": find_mentioned_majors(query),
            "mentioned_scope": str(parsed.get("mentioned_scope", "unknown") or "unknown"),
            "reason": str(parsed.get("reason", "") or ""),
            "classifier": "llm_prompt",
        }
    except Exception as exc:
        print(f"[intent llm fallback] {exc}")
        return None


def classify_intent_cached(query: str, llm: Tongyi | None) -> dict[str, Any]:
    """带缓存的意图识别入口，避免重复问题反复调用模型。"""

    cache_key = build_cache_key("intent", query)
    cached = INTENT_CACHE.get(cache_key)
    if cached:
        return cached
    intent_info = classify_intent_with_llm(query, llm) or classify_intent(query)
    # LLM 分类失败时自动退回规则分类，保证系统在模型波动时仍可用。
    INTENT_CACHE.set(cache_key, intent_info)
    return intent_info
