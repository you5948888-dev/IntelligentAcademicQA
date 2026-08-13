"""知识库管理API路由。"""

from typing import Optional, List
from pydantic import BaseModel, Field

from fastapi import APIRouter, HTTPException, Query

from ..services.knowledge_base_service import KnowledgeBaseService
from ..core import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/knowledge-base", tags=["知识库管理"])


@router.get("/documents", summary="获取文档列表")
async def get_documents(
    status: Optional[str] = Query(None, description="文档状态过滤"),
    limit: int = Query(50, ge=1, le=100, description="返回数量"),
    offset: int = Query(0, ge=0, description="偏移量"),
):
    """获取知识库文档列表。"""
    try:
        documents = KnowledgeBaseService.get_documents(
            status=status,
            limit=limit,
            offset=offset,
        )
        return {"status": "success", "data": documents}
    except Exception as e:
        logger.error(f"获取文档列表失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/documents/{document_id}", summary="获取文档详情")
async def get_document(document_id: int):
    """获取文档详情。"""
    try:
        document = KnowledgeBaseService.get_document(document_id)
        return {"status": "success", "data": document}
    except Exception as e:
        logger.error(f"获取文档详情失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/documents/{document_id}", summary="删除文档")
async def delete_document(document_id: int):
    """删除文档。"""
    try:
        KnowledgeBaseService.delete_document(document_id)
        return {"status": "success", "message": "文档已删除"}
    except Exception as e:
        logger.error(f"删除文档失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/statistics", summary="获取知识库统计")
async def get_statistics():
    """获取知识库统计数据。"""
    try:
        stats = KnowledgeBaseService.get_statistics()
        return {"status": "success", "data": stats}
    except Exception as e:
        logger.error(f"获取知识库统计失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))
