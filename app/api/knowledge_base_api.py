"""知识库管理API（重构版）。"""

from typing import Optional, List
from fastapi import APIRouter, HTTPException, UploadFile, File, Form

from ..services.knowledge_base_service import KnowledgeBaseService
from ..core import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/knowledge-base", tags=["知识库管理"])


@router.post("/upload", summary="上传文档")
async def upload_document(
    file: UploadFile = File(..., description="文档文件"),
    doc_type: str = Form("other", description="文档类型"),
    student_level: str = Form("all", description="学生层次"),
    college: Optional[str] = Form(None, description="学院"),
    major: Optional[str] = Form(None, description="专业"),
    year: Optional[str] = Form(None, description="年份"),
    auto_detect: bool = Form(True, description="自动识别元数据"),
):
    """上传文档到知识库
    
    支持格式：PDF、Word、TXT、Markdown
    """
    try:
        # 检查文件类型
        allowed = [".pdf", ".doc", ".docx", ".txt", ".md"]
        file_ext = "." + file.filename.split(".")[-1].lower()
        
        if file_ext not in allowed:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的文件类型: {file_ext}"
            )
        
        # 读取文件
        content = await file.read()
        
        # 上传
        result = KnowledgeBaseService.upload_document(
            file_content=content,
            filename=file.filename,
            doc_type=doc_type,
            student_level=student_level,
            college=college,
            major=major,
            year=year,
            auto_detect=auto_detect,
        )
        
        return {"status": "success", "data": result}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"上传失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/documents", summary="获取文档列表")
async def get_documents(
    doc_type: Optional[str] = None,
    student_level: Optional[str] = None,
    college: Optional[str] = None,
    status: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
):
    """获取文档列表（支持过滤）"""
    try:
        documents = KnowledgeBaseService.get_documents(
            doc_type=doc_type,
            student_level=student_level,
            college=college,
            status=status,
            limit=limit,
            offset=offset,
        )
        return {"status": "success", "data": documents}
    except Exception as e:
        logger.error(f"获取文档列表失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/documents/{doc_id}", summary="获取文档详情")
async def get_document(doc_id: int):
    """获取文档详情"""
    try:
        document = KnowledgeBaseService.get_document(doc_id)
        return {"status": "success", "data": document}
    except Exception as e:
        logger.error(f"获取文档详情失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/documents/{doc_id}", summary="删除文档")
async def delete_document(doc_id: int):
    """删除文档"""
    try:
        KnowledgeBaseService.delete_document(doc_id)
        return {"status": "success", "message": "文档已删除"}
    except Exception as e:
        logger.error(f"删除文档失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/statistics", summary="获取统计信息")
async def get_statistics():
    """获取知识库统计"""
    try:
        stats = KnowledgeBaseService.get_statistics()
        return {"status": "success", "data": stats}
    except Exception as e:
        logger.error(f"获取统计失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/doc-types", summary="获取文档类型")
async def get_doc_types():
    """获取文档类型列表"""
    return {"status": "success", "data": KnowledgeBaseService.get_doc_types()}


@router.get("/student-levels", summary="获取学生层次")
async def get_student_levels():
    """获取学生层次列表"""
    return {"status": "success", "data": KnowledgeBaseService.get_student_levels()}


@router.get("/colleges", summary="获取学院列表")
async def get_colleges():
    """获取学院列表"""
    return {"status": "success", "data": KnowledgeBaseService.get_colleges()}
