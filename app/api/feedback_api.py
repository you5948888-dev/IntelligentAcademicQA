"""反馈API路由。"""

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from ..core import get_logger
from ..services.feedback_service import FeedbackService
from ..services.recommendation_service import RecommendationService

logger = get_logger(__name__)

router = APIRouter(prefix="/api", tags=["反馈与推荐"])


class SubmitFeedbackRequest(BaseModel):
    """提交反馈请求。"""

    message_id: int = Field(..., description="消息ID")
    user_id: int | None = Field(None, description="用户ID")
    rating: int | None = Field(None, ge=1, le=5, description="评分（1-5）")
    comment: str | None = Field(None, max_length=1000, description="评论")
    feedback_type: str = Field(
        "rating", pattern="^(rating|correction|suggestion)$", description="反馈类型"
    )


@router.post("/feedbacks", summary="提交反馈")
async def submit_feedback(request: SubmitFeedbackRequest):
    """提交对回答的反馈。"""
    try:
        feedback = FeedbackService.submit_feedback(
            message_id=request.message_id,
            user_id=request.user_id,
            rating=request.rating,
            comment=request.comment,
            feedback_type=request.feedback_type,
        )
        return {"status": "success", "data": feedback}
    except Exception as e:
        logger.error(f"提交反馈失败: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/feedbacks/statistics", summary="获取反馈统计")
async def get_feedback_statistics():
    """获取反馈统计数据。"""
    try:
        stats = FeedbackService.get_feedback_statistics()
        return {"status": "success", "data": stats}
    except Exception as e:
        logger.error(f"获取反馈统计失败: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/feedbacks/recent", summary="获取最近反馈")
async def get_recent_feedbacks(
    limit: int = Query(50, ge=1, le=100, description="返回数量"),
    offset: int = Query(0, ge=0, description="偏移量"),
):
    """获取最近的反馈列表。"""
    try:
        feedbacks = FeedbackService.get_recent_feedbacks(limit=limit, offset=offset)
        return {"status": "success", "data": feedbacks}
    except Exception as e:
        logger.error(f"获取反馈列表失败: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/recommendations", summary="获取问题推荐")
async def get_recommendations(
    conversation_id: int | None = Query(None, description="对话ID"),
    limit: int = Query(5, ge=1, le=10, description="推荐数量"),
):
    """获取问题推荐。"""
    try:
        recommendations = RecommendationService.get_recommendations(
            conversation_id=conversation_id,
            limit=limit,
        )
        return {"status": "success", "data": recommendations}
    except Exception as e:
        logger.error(f"获取推荐失败: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/recommendations/similar", summary="获取相似问题")
async def get_similar_questions(
    question: str = Query(..., description="用户问题"),
    limit: int = Query(5, ge=1, le=10, description="推荐数量"),
):
    """获取相似问题推荐。"""
    try:
        similar = RecommendationService.get_similar_questions(
            question=question,
            limit=limit,
        )
        return {"status": "success", "data": similar}
    except Exception as e:
        logger.error(f"获取相似问题失败: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e
