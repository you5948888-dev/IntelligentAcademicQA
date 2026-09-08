"""对话API路由。"""

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from ..core import get_logger
from ..services.conversation_service import ConversationService

logger = get_logger(__name__)

router = APIRouter(prefix="/api/conversations", tags=["对话管理"])


class CreateConversationRequest(BaseModel):
    """创建对话请求。"""

    title: str = Field(default="新对话", max_length=200)
    user_id: int | None = None


class UpdateTitleRequest(BaseModel):
    """更新标题请求。"""

    title: str = Field(..., max_length=200)


class AddMessageRequest(BaseModel):
    """添加消息请求。"""

    role: str = Field(..., pattern="^(user|assistant|system)$")
    content: str = Field(..., min_length=1)
    metadata: dict | None = None


@router.post("", summary="创建对话")
async def create_conversation(request: CreateConversationRequest):
    """创建新对话。"""
    try:
        conversation = ConversationService.create_conversation(
            user_id=request.user_id,
            title=request.title,
        )
        return {"status": "success", "data": conversation}
    except Exception as e:
        logger.error(f"创建对话失败: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("", summary="获取对话列表")
async def get_conversations(
    user_id: int | None = Query(None, description="用户ID"),
    limit: int = Query(50, ge=1, le=100, description="返回数量"),
    offset: int = Query(0, ge=0, description="偏移量"),
):
    """获取对话列表。"""
    try:
        conversations = ConversationService.get_conversations(
            user_id=user_id,
            limit=limit,
            offset=offset,
        )
        return {"status": "success", "data": conversations}
    except Exception as e:
        logger.error(f"获取对话列表失败: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/{conversation_id}", summary="获取对话详情")
async def get_conversation(conversation_id: int):
    """获取对话详情（包含消息）。"""
    try:
        conversation = ConversationService.get_conversation(conversation_id)
        return {"status": "success", "data": conversation}
    except Exception as e:
        logger.error(f"获取对话详情失败: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.put("/{conversation_id}/title", summary="更新对话标题")
async def update_conversation_title(
    conversation_id: int,
    request: UpdateTitleRequest,
):
    """更新对话标题。"""
    try:
        conversation = ConversationService.update_conversation_title(
            conversation_id=conversation_id,
            title=request.title,
        )
        return {"status": "success", "data": conversation}
    except Exception as e:
        logger.error(f"更新对话标题失败: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.delete("/{conversation_id}", summary="删除对话")
async def delete_conversation(conversation_id: int):
    """删除对话（软删除）。"""
    try:
        ConversationService.delete_conversation(conversation_id)
        return {"status": "success", "message": "对话已删除"}
    except Exception as e:
        logger.error(f"删除对话失败: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/{conversation_id}/messages", summary="添加消息")
async def add_message(
    conversation_id: int,
    request: AddMessageRequest,
):
    """添加消息到对话。"""
    try:
        message = ConversationService.add_message(
            conversation_id=conversation_id,
            role=request.role,
            content=request.content,
            metadata=request.metadata,
        )
        return {"status": "success", "data": message}
    except Exception as e:
        logger.error(f"添加消息失败: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/{conversation_id}/messages", summary="获取消息历史")
async def get_messages(
    conversation_id: int,
    limit: int = Query(100, ge=1, le=500, description="返回数量"),
    offset: int = Query(0, ge=0, description="偏移量"),
):
    """获取对话的消息历史。"""
    try:
        messages = ConversationService.get_messages(
            conversation_id=conversation_id,
            limit=limit,
            offset=offset,
        )
        return {"status": "success", "data": messages}
    except Exception as e:
        logger.error(f"获取消息历史失败: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e
