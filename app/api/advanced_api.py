"""智能体高级功能API。

提供记忆、反思、人工干预的API接口。
"""

from typing import List

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from ..core import get_logger
from ..human_in_loop import get_human_in_loop
from ..memory import get_memory_manager
from ..reflection import reflect_answer

logger = get_logger(__name__)

router = APIRouter(prefix="/api/advanced", tags=["高级功能"])


# ========== 记忆 API ==========


@router.get("/memory/context", summary="获取对话上下文")
async def get_memory_context(
    user_id: int | None = Query(None),
    conversation_id: int | None = Query(None),
    max_tokens: int = Query(2000),
):
    """获取对话上下文。"""
    try:
        manager = get_memory_manager(user_id, conversation_id)
        context = manager.get_context(max_tokens)
        recent = manager.get_recent_messages(10)
        return {
            "status": "success",
            "data": {
                "context": context,
                "recent_messages": recent,
            },
        }
    except Exception as e:
        logger.error(f"获取上下文失败: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/memory/message", summary="添加消息到记忆")
async def add_memory_message(
    content: str = Query(...),
    role: str = Query("user"),
    user_id: int | None = Query(None),
    conversation_id: int | None = Query(None),
):
    """添加消息到记忆。"""
    try:
        manager = get_memory_manager(user_id, conversation_id)
        manager.add_message(content, role)
        return {"status": "success"}
    except Exception as e:
        logger.error(f"添加消息失败: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/memory/search", summary="搜索历史记忆")
async def search_memory(
    query: str = Query(...),
    user_id: int | None = Query(None),
    limit: int = Query(5),
):
    """搜索历史记忆。"""
    try:
        manager = get_memory_manager(user_id)
        results = manager.search_history(query, limit)
        return {"status": "success", "data": results}
    except Exception as e:
        logger.error(f"搜索记忆失败: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


# ========== 反思 API ==========


class ReflectRequest(BaseModel):
    """反思请求。"""

    query: str = Field(..., description="用户问题")
    answer: str = Field(..., description="生成的答案")
    context: str = Field("", description="检索上下文（兼容单个字符串）")
    contexts: List[str] | None = Field(None, description="检索上下文片段列表")


@router.post("/reflection/evaluate", summary="评估答案质量")
async def evaluate_answer(request: ReflectRequest):
    """评估答案质量。"""
    try:
        contexts = (
            request.contexts
            if request.contexts is not None
            else ([request.context] if request.context else None)
        )
        result = reflect_answer(
            query=request.query,
            answer=request.answer,
            contexts=contexts,
        )
        return {"status": "success", "data": result.to_dict()}
    except Exception as e:
        logger.error(f"评估失败: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


# ========== 人工干预 API ==========


class ReviewActionRequest(BaseModel):
    """审核操作请求。"""

    reviewer: str = Field(..., description="审核人")
    comment: str = Field("", description="审核意见")
    modified_answer: str | None = Field(None, description="修改后的答案")


@router.get("/review/pending", summary="获取待审核列表")
async def get_pending_reviews(limit: int = Query(10)):
    """获取待审核列表。"""
    try:
        hitl = get_human_in_loop()
        reviews = hitl.get_pending_reviews(limit)
        return {"status": "success", "data": [r.to_dict() for r in reviews]}
    except Exception as e:
        logger.error(f"获取待审核列表失败: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/review/{request_id}/approve", summary="批准审核")
async def approve_review(request_id: str, request: ReviewActionRequest):
    """批准审核请求。"""
    try:
        hitl = get_human_in_loop()
        success = hitl.approve(request_id, request.reviewer, request.comment)
        if not success:
            raise HTTPException(status_code=404, detail="审核请求不存在")
        return {"status": "success"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"批准审核失败: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/review/{request_id}/reject", summary="拒绝审核")
async def reject_review(request_id: str, request: ReviewActionRequest):
    """拒绝审核请求。"""
    try:
        hitl = get_human_in_loop()
        success = hitl.reject(request_id, request.reviewer, request.comment)
        if not success:
            raise HTTPException(status_code=404, detail="审核请求不存在")
        return {"status": "success"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"拒绝审核失败: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/review/{request_id}/modify", summary="修改答案")
async def modify_review(request_id: str, request: ReviewActionRequest):
    """修改审核请求的答案。"""
    try:
        if not request.modified_answer:
            raise HTTPException(status_code=400, detail="需要提供修改后的答案")

        hitl = get_human_in_loop()
        success = hitl.modify(
            request_id,
            request.reviewer,
            request.modified_answer,
            request.comment,
        )
        if not success:
            raise HTTPException(status_code=404, detail="审核请求不存在")
        return {"status": "success"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"修改答案失败: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/review/statistics", summary="获取审核统计")
async def get_review_statistics():
    """获取审核统计信息。"""
    try:
        hitl = get_human_in_loop()
        stats = hitl.get_statistics()
        return {"status": "success", "data": stats}
    except Exception as e:
        logger.error(f"获取统计失败: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e
