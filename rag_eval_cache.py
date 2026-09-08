"""流式问答封装。

答辩定位：
- `invoke_rag` 是后端真正被 `/chat/stream` 调用的异步生成器。
- 先产出模型回答，再附加 DEBUG_JSON、SOURCES_JSON 和可读来源文本，前端据此展示溯源与调试信息。
"""

import asyncio
import json
from typing import Any

from app.core.logger import get_logger
from retrieve import get_llm, get_rag_chain, retrieve_documents

logger = get_logger("rag.eval_cache")

DEBUG_START = "\n\n<<<DEBUG_JSON_START>>>\n"
DEBUG_END = "\n<<<DEBUG_JSON_END>>>\n"
SOURCES_START = "\n\n<<<SOURCES_START>>>\n"
SOURCES_END = "\n<<<SOURCES_END>>>\n"
SOURCES_JSON_START = "\n\n<<<SOURCES_JSON_START>>>\n"
SOURCES_JSON_END = "\n<<<SOURCES_JSON_END>>>\n"
# 这些分隔符是后端和前端约定的“隐藏协议”：
# 普通文本给用户看，DEBUG_JSON 给调试页看，SOURCES_JSON 给溯源按钮看。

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


async def invoke_rag(
    query: str, conversation_id: int, history: list[dict[str, Any]], options: dict | None = None
):
    """执行一次完整 RAG 问答，并以流式 chunk 形式返回给前端。"""

    user_input = {"query": query, "history": history}
    # 先检索，得到证据和调试信息；再把证据交给生成链。
    retrieve_result = retrieve_documents(user_input, llm, options=options)
    rag_chain = get_rag_chain(retrieve_result, llm)

    answer = ""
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

    # 最后写入当前会话历史，下一轮问题改写时可以理解上下文。
    history.append({"role": "user", "content": query, "conversation_id": conversation_id})
    history.append({"role": "ai", "content": answer, "conversation_id": conversation_id})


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
