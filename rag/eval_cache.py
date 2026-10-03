"""流式问答封装。

答辩定位：
- `invoke_rag` 是后端真正被 `/chat/stream` 调用的异步生成器。
- 先产出模型回答，再附加 DEBUG_JSON、SOURCES_JSON 和可读来源文本，前端据此展示溯源与调试信息。
- 回答阶段按「多智能体开关」分流：简单问题走纯 RAG 链，复杂问题交给多智能体协作/编排，
  两条路径产出的隐藏协议完全一致，前端无需感知差异。
"""

import asyncio
import json
from collections.abc import Iterator
from typing import Any

from app.core.logger import get_logger
from rag.retrieval.formatting import format_docs
from rag.retrieve import get_llm, get_rag_chain, retrieve_documents

logger = get_logger("rag.eval_cache")

DEBUG_START = "\n\n<<<DEBUG_JSON_START>>>\n"
DEBUG_END = "\n<<<DEBUG_JSON_END>>>\n"
SOURCES_START = "\n\n<<<SOURCES_START>>>\n"
SOURCES_END = "\n<<<SOURCES_END>>>\n"
SOURCES_JSON_START = "\n\n<<<SOURCES_JSON_START>>>\n"
SOURCES_JSON_END = "\n<<<SOURCES_JSON_END>>>\n"
# 这些分隔符是后端和前端约定的“隐藏协议”：
# 普通文本给用户看，DEBUG_JSON 给调试页看，SOURCES_JSON 给溯源按钮看。

# 多智能体回答是整段算好后切片吐出的，这里控制分片长度以保留“打字机式”流式观感。
STREAM_CHUNK_SIZE = 24

chat_history: list[dict[str, Any]] = []
llm = get_llm()


def build_source_footer(sources: list[dict[str, Any]]) -> str:
    """构造纯文本来源列表，作为结构化 JSON 之外的可读兜底。"""

    if not sources:
        return "暂无命中文档"

    lines = []
    for index, source in enumerate(sources, start=1):
        lines.append(
            f"[{index}] {source['college']}-{source['major']} | {source['source_file']} | 第{source['page']}页"
        )
        lines.append(f"    {source['snippet']}")
    return "\n".join(lines)


def _stream_text(text: str, chunk_size: int = STREAM_CHUNK_SIZE) -> Iterator[str]:
    """把完整答案切成小片，交给前端逐片渲染。"""

    for start in range(0, len(text), chunk_size):
        yield text[start : start + chunk_size]


async def _agent_answer(
    query: str,
    conversation_id: int,
    history: list[dict[str, Any]],
    retrieve_result: dict[str, Any],
    options: dict | None,
    fallback_mode: str,
) -> tuple[str, str]:
    """调用多智能体完成回答，返回 (答案, 实际使用的协作模式)。

    检索已经在本函数调用前完成，证据以 retrieval_context 形式共享给各节点，
    避免多智能体链路重复检索。
    """
    from app.services.qa_service import QAService

    result = await QAService.answer_question_async(
        query=query,
        conversation_id=conversation_id,
        retrieval_context=format_docs(retrieve_result["documents"]),
        sources=retrieve_result["sources"],
        options=options,
        history=history,
    )
    return (result.get("answer") or "").strip(), result.get("mode") or fallback_mode


def _record_turn(
    conversation_id: int,
    query: str,
    answer: str,
    history: list[dict[str, Any]],
) -> None:
    """把本轮问答写入对话记忆，使下一轮追问可以继承上下文。

    记忆写入失败不能影响已经流式输出的回答，因此单独兜底。
    """
    try:
        from app.memory.conversation_memory import conversation_memory

        conversation_memory.record_turn(conversation_id, query, answer)
    except Exception:
        logger.exception("对话记忆写入失败")

    # 兼容既有调用方：它们自己维护的 history 列表也需要看到本轮对话。
    history.append({"role": "user", "content": query, "conversation_id": conversation_id})
    history.append({"role": "ai", "content": answer, "conversation_id": conversation_id})


def _audit_query(conversation_id: int, mode: str, source_count: int) -> None:
    """记录企业级审计日志（只落元数据，不落问题原文），失败不影响主流程。"""

    try:
        from app.enterprise.audit import AuditAction, log_audit

        log_audit(
            action=AuditAction.QUERY_SUBMIT,
            details={
                "conversation_id": conversation_id,
                "mode": mode,
                "source_count": source_count,
            },
        )
    except Exception:
        logger.exception("审计日志写入失败")


async def invoke_rag(
    query: str, conversation_id: int, history: list[dict[str, Any]], options: dict | None = None
):
    """执行一次完整 RAG 问答，并以流式 chunk 形式返回给前端。"""

    from app.agents.router import AgentRouter

    # 多轮对话记忆：调用方没带历史时，从全局对话记忆里取，让追问能理解上下文。
    if not history:
        from app.memory.conversation_memory import conversation_memory

        history = conversation_memory.get_history(conversation_id)

    user_input = {"query": query, "history": history}
    # 先检索，得到证据和调试信息；再把证据交给生成链。
    retrieve_result = retrieve_documents(user_input, llm, options=options)

    plan = AgentRouter.get_execution_plan(query)
    # 调试面板能看到这次到底走了哪条链路，便于演示「多智能体开关」。
    retrieve_result["debug"]["agent_plan"] = plan

    mode = "rag"
    prefetched = ""
    if plan["use_agents"]:
        try:
            prefetched, mode = await _agent_answer(
                query, conversation_id, history, retrieve_result, options, plan["orchestration"]
            )
        except Exception:
            logger.exception("多智能体链路失败，回退到纯 RAG 生成")

    answer = ""
    if prefetched:
        for chunk in _stream_text(prefetched):
            answer += chunk
            yield chunk
    else:
        if plan["use_agents"]:
            mode = "rag_fallback"
        rag_chain = get_rag_chain(retrieve_result, llm)
        try:
            async for chunk in rag_chain.astream(user_input):
                # 这里边生成边 yield，前端才能实现“打字机式”流式显示。
                answer += chunk
                yield chunk
        except Exception as exc:
            logger.warning("生成链路回退，返回检索证据：%s", exc)
            fallback_answer = (
                "模型服务当前连接异常，未能完成最终生成。\n"
                "我已经完成了检索，你可以先参考下面的证据片段，或稍后重试。"
            )
            answer += fallback_answer
            yield fallback_answer

    debug_json = json.dumps(retrieve_result["debug"], ensure_ascii=False, indent=2)
    # 模型回答结束后再发送调试 JSON，前端会把它从正文中剥离出来。
    yield DEBUG_START + debug_json + DEBUG_END

    sources_json = json.dumps(retrieve_result["sources"], ensure_ascii=False)
    # 结构化来源给“查看原文”按钮使用，包含 file_path/page/snippet。
    yield SOURCES_JSON_START + sources_json + SOURCES_JSON_END

    source_footer = build_source_footer(retrieve_result["sources"])
    # 文本来源作为最终兜底，保证即使 JSON 解析失败也能看到参考片段。
    yield SOURCES_START + source_footer + SOURCES_END

    # 写入对话记忆与审计日志：供下一轮改写理解和企业级合规追溯。
    _record_turn(conversation_id, query, answer, history)
    _audit_query(conversation_id, mode, len(retrieve_result["sources"]))


if __name__ == "__main__":

    async def main():
        async for chunk in invoke_rag(
            query="人工智能专业毕业学分要求是什么",
            conversation_id=1,
            history=chat_history,
            options={
                "multi_query": True,
                "hyde": True,
                "rerank": True,
                "top_k": 6,
                "search_type": "hybrid",
            },
        ):
            print(chunk, end="", flush=True)

    asyncio.run(main())
