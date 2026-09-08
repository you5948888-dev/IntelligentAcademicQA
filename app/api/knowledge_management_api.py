"""
知识库管理API

功能：
1. 文档上传
2. 文档列表
3. 文档详情
4. 文档删除
5. 知识库统计
"""

from typing import List

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from ..core import get_logger
from ..services.knowledge_service import (
    delete_document,
    get_document,
    get_statistics,
    knowledge_base_service,
    list_documents,
    upload_document,
)

logger = get_logger(__name__)

router = APIRouter(prefix="/api/knowledge-base", tags=["知识库管理"])


@router.post("/upload", summary="上传文档")
async def upload_file(
    file: UploadFile = File(..., description="文档文件"),
    doc_type: str | None = Form(None, description="文档类型"),
    student_level: str | None = Form(None, description="学生层次"),
    college: str | None = Form(None, description="学院"),
    major: str | None = Form(None, description="专业"),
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
                detail=f"不支持的文件类型: {file_ext}，支持: {', '.join(allowed_extensions)}",
            )

        # 读取文件内容
        content = await file.read()

        # 上传文档
        result = upload_document(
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
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/upload/batch", summary="批量上传文档")
async def upload_batch(
    files: List[UploadFile] = File(..., description="文档文件列表"),
    doc_type: str | None = Form(None, description="文档类型"),
    student_level: str | None = Form(None, description="学生层次"),
    college: str | None = Form(None, description="学院"),
):
    """批量上传文档"""
    try:
        results = []
        errors = []

        for file in files:
            try:
                content = await file.read()
                result = upload_document(
                    file_content=content,
                    filename=file.filename,
                    doc_type=doc_type,
                    student_level=student_level,
                    college=college,
                )
                results.append(result)
            except Exception as e:
                errors.append(
                    {
                        "filename": file.filename,
                        "error": str(e),
                    }
                )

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
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/documents", summary="获取文档列表")
async def get_documents(
    doc_type: str | None = None,
    student_level: str | None = None,
    college: str | None = None,
    limit: int = 50,
    offset: int = 0,
):
    """获取知识库文档列表"""
    try:
        documents = list_documents(
            doc_type=doc_type,
            student_level=student_level,
            college=college,
            limit=limit,
            offset=offset,
        )

        return {
            "status": "success",
            "data": documents,
            "total": len(documents),
        }

    except Exception as e:
        logger.error(f"获取文档列表失败: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/documents/{doc_id}", summary="获取文档详情")
async def get_document_detail(doc_id: str):
    """获取文档详情"""
    try:
        document = get_document(doc_id)

        if not document:
            raise HTTPException(status_code=404, detail="文档不存在")

        return {
            "status": "success",
            "data": document,
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"获取文档详情失败: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.delete("/documents/{doc_id}", summary="删除文档")
async def delete_document_api(doc_id: str):
    """删除文档"""
    try:
        success = delete_document(doc_id)

        if not success:
            raise HTTPException(status_code=404, detail="文档不存在")

        return {
            "status": "success",
            "message": "文档删除成功",
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"删除文档失败: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/documents/{doc_id}/reindex", summary="重新索引文档")
async def reindex_document(doc_id: str):
    """重新索引文档"""
    try:
        success = knowledge_base_service.reindex_document(doc_id)

        if not success:
            raise HTTPException(status_code=404, detail="文档不存在")

        return {
            "status": "success",
            "message": "文档重新索引成功",
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"重新索引失败: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/statistics", summary="获取知识库统计")
async def get_knowledge_statistics():
    """获取知识库统计信息"""
    try:
        stats = get_statistics()

        return {
            "status": "success",
            "data": stats,
        }

    except Exception as e:
        logger.error(f"获取统计失败: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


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
            "计算机学院",
            "水利学院",
            "电气工程学院",
            "土木与交通学院",
            "机械学院",
            "环境与市政工程学院",
            "管理与经济学院",
            "数学与统计学院",
            "外国语学院",
            "法学院",
            "艺术学院",
            "建筑学院",
            "材料学院",
            "地球科学与工程学院",
            "测绘与地理信息学院",
            "能源与动力工程学院",
            "公共管理学院",
            "信息工程学院",
            "水资源学院",
        ],
    }
