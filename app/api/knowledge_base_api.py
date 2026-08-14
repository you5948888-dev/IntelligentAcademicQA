"""知识库管理API路由（扩展版）。

增加：
- 文档上传
- 批量操作
- 文档分类
"""

from typing import Optional, List
from pydantic import BaseModel, Field
from fastapi import APIRouter, HTTPException, Query, UploadFile, File, Form

from ..services.knowledge_base_service import KnowledgeBaseService
from ..core import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/knowledge-base", tags=["知识库管理"])


@router.post("/upload", summary="上传文档")
async def upload_document(
    file: UploadFile = File(..., description="文档文件"),
    doc_type: Optional[str] = Form(None, description="文档类型"),
    student_level: Optional[str] = Form(None, description="学生层次"),
    college: Optional[str] = Form(None, description="学院"),
    major: Optional[str] = Form(None, description="专业"),
):
    """上传文档到知识库
    
    支持格式：PDF、Word、TXT、Markdown
    """
    try:
        # 检查文件类型
        allowed_extensions = [".pdf", ".doc", ".docx", ".txt", ".md", ".markdown"]
        file_ext = "." + file.filename.split(".")[-1].lower()
        
        if file_ext not in allowed_extensions:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的文件类型: {file_ext}，支持: {', '.join(allowed_extensions)}"
            )
        
        # 读取文件内容
        content = await file.read()
        
        # 上传文档
        result = KnowledgeBaseService.upload_document(
            file_content=content,
            filename=file.filename,
            doc_type=doc_type,
            student_level=student_level,
            college=college,
            major=major,
        )
        
        return {
            "status": "success",
            "message": "文档上传成功",
            "data": result,
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"文档上传失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/upload/batch", summary="批量上传文档")
async def upload_batch(
    files: List[UploadFile] = File(..., description="文档文件列表"),
    doc_type: Optional[str] = Form(None, description="文档类型"),
    student_level: Optional[str] = Form(None, description="学生层次"),
    college: Optional[str] = Form(None, description="学院"),
):
    """批量上传文档"""
    try:
        results = []
        errors = []
        
        for file in files:
            try:
                content = await file.read()
                result = KnowledgeBaseService.upload_document(
                    file_content=content,
                    filename=file.filename,
                    doc_type=doc_type,
                    student_level=student_level,
                    college=college,
                )
                results.append(result)
            except Exception as e:
                errors.append({
                    "filename": file.filename,
                    "error": str(e),
                })
        
        return {
            "status": "success",
            "data": {
                "success_count": len(results),
                "error_count": len(errors),
                "results": results,
                "errors": errors,
            },
        }
        
    except Exception as e:
        logger.error(f"批量上传失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/documents", summary="获取文档列表")
async def get_documents(
    status: Optional[str] = Query(None, description="文档状态过滤"),
    doc_type: Optional[str] = Query(None, description="文档类型过滤"),
    student_level: Optional[str] = Query(None, description="学生层次过滤"),
    college: Optional[str] = Query(None, description="学院过滤"),
    limit: int = Query(50, ge=1, le=100, description="返回数量"),
    offset: int = Query(0, ge=0, description="偏移量"),
):
    """获取知识库文档列表。"""
    try:
        documents = KnowledgeBaseService.get_documents(
            status=status,
            doc_type=doc_type,
            student_level=student_level,
            college=college,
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
        logger.error(f"获取统计失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/doc-types", summary="获取文档类型列表")
async def get_doc_types():
    """获取支持的文档类型"""
    return {
        "status": "success",
        "data": [
            {"value": "training_plan", "label": "培养方案"},
            {"value": "student_handbook", "label": "学生手册"},
            {"value": "course_outline", "label": "课程大纲"},
            {"value": "notice", "label": "通知公告"},
            {"value": "policy", "label": "政策文件"},
            {"value": "faq", "label": "常见问题"},
            {"value": "other", "label": "其他"},
        ],
    }


@router.get("/student-levels", summary="获取学生层次列表")
async def get_student_levels():
    """获取学生层次列表"""
    return {
        "status": "success",
        "data": [
            {"value": "undergraduate", "label": "本科生"},
            {"value": "graduate", "label": "研究生"},
            {"value": "doctoral", "label": "博士生"},
            {"value": "all", "label": "通用"},
        ],
    }


@router.get("/colleges", summary="获取学院列表")
async def get_colleges():
    """获取学院列表"""
    return {
        "status": "success",
        "data": [
            "计算机学院", "水利学院", "电气工程学院", "土木与交通学院",
            "机械学院", "环境与市政工程学院", "管理与经济学院",
            "数学与统计学院", "外国语学院", "法学院", "艺术学院",
            "建筑学院", "材料学院", "信息工程学院",
        ],
    }
