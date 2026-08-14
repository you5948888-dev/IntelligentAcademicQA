"""问答API路由。

支持多模型切换。
"""

from typing import Optional
from pydantic import BaseModel, Field
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from ..core import get_logger
from ..core.simple_llm_factory import create_llm, get_llm_config, list_available_models

logger = get_logger(__name__)

router = APIRouter(tags=["问答"])


class ChatRequest(BaseModel):
    """问答请求"""
    query: str = Field(..., description="用户问题")
    conversation_id: Optional[int] = Field(None, description="对话ID")
    model: Optional[str] = Field(None, description="模型ID（可选，不填使用默认）")
    options: Optional[dict] = Field(None, description="检索选项")


@router.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """流式问答接口"""
    try:
        # 获取LLM（根据请求中的model参数或默认配置）
        llm = create_llm(request.model)
        
        # 导入RAG流程
        from ..rag_eval_cache import invoke_rag
        
        # 构建输入
        input_data = {
            "query": request.query,
            "history": [],
        }
        
        # 流式返回
        async def generate():
            async for chunk in invoke_rag(
                query=request.query,
                conversation_id=request.conversation_id or 1,
                history=[],
                options=request.options,
            ):
                yield f"data: {chunk}\n\n"
        
        return StreamingResponse(generate(), media_type="text/event-stream")
        
    except Exception as e:
        logger.error(f"问答失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/models/available")
async def get_available_models():
    """获取可用模型列表"""
    models = list_available_models()
    return {"status": "success", "data": models}
