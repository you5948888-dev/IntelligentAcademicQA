"""问答API路由。

支持多模型切换。
"""

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ..core import get_logger
from ..core.simple_llm_factory import create_llm, list_available_models
from ..memory.conversation_memory import conversation_memory

logger = get_logger(__name__)

router = APIRouter(tags=["问答"])

# 用户问题长度上限，与根目录 app.py 的 /chat/stream 校验保持一致。
MAX_QUERY_LENGTH = 512


class ChatRequest(BaseModel):
    """问答请求"""

    query: str = Field(..., description="用户问题")
    conversation_id: int | None = Field(None, description="对话ID")
    model: str | None = Field(None, description="模型ID（可选，不填使用默认）")
    options: dict | None = Field(None, description="检索选项")


@router.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """流式问答接口"""
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="问题不能为空")
    if len(query) > MAX_QUERY_LENGTH:
        raise HTTPException(status_code=400, detail=f"问题过长，请控制在{MAX_QUERY_LENGTH}字以内")

    # 获取LLM（根据请求中的model参数或默认配置）
    try:
        create_llm(request.model)
    except Exception:
        logger.exception("模型切换失败")
        raise HTTPException(status_code=500, detail="模型服务暂不可用，请稍后重试") from None

    # 复用 rag_eval_cache.invoke_rag（唯一问答实现），保证 HTTP 入口与脚本行为一致。
    from rag_eval_cache import invoke_rag

    conversation_id = request.conversation_id or 1
    # 真实多轮历史来自对话记忆，使追问能够继承上文。
    history = conversation_memory.get_history(conversation_id)

    async def stream():
        async for chunk in invoke_rag(
            query=query,
            conversation_id=conversation_id,
            history=history,
            options=request.options,
        ):
            yield _to_sse(chunk)

    return StreamingResponse(stream(), media_type="text/event-stream")


def _to_sse(chunk: str) -> str:
    """把一段原始文本编码为合法的 SSE 事件。

    `invoke_rag` 的 chunk 内部可能含换行（DEBUG/SOURCES 隐藏协议段），直接拼接
    `data: {chunk}\\n\\n` 会产出非法分帧、丢失换行。这里按 SSE 规范把每行拆成一条
    `data:` 行，事件以空行结束，前端按行聚合即可无损还原原文。
    """

    normalized = chunk.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")
    return "".join(f"data: {line}\n" for line in lines) + "\n"


@router.get("/models/available")
async def get_available_models():
    """获取可用模型列表"""
    models = list_available_models()
    return {"status": "success", "data": models}
