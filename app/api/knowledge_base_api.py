"""知识库管理API。

异常统一交给 `app.middleware.exception_handler` 兜底：业务异常按其状态码返回，
未预期异常只返回通用文案，内部细节仅进日志（不通过 HTTP 响应泄漏）。
"""

import asyncio
import os
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from ..core import get_logger
from ..services.knowledge_base_service import DocumentMetadata, KnowledgeBaseService

logger = get_logger(__name__)

router = APIRouter(prefix="/api/knowledge-base", tags=["知识库管理"])

# 单个上传文件大小上限（MB），与根应用 app.py 保持一致，可用环境变量覆盖
MAX_UPLOAD_SIZE_MB = int(os.getenv("MAX_UPLOAD_SIZE_MB", "50"))

SUPPORTED_EXTENSIONS = {".pdf", ".doc", ".docx", ".txt", ".md", ".markdown", ".xls", ".xlsx"}


@router.post("/upload", summary="上传文档")
async def upload_document(
    file: UploadFile = File(..., description="文档文件"),
    doc_type: str = Form("other", description="文档类型"),
    student_level: str = Form("all", description="学生层次"),
    college: str | None = Form(None, description="学院"),
    major: str | None = Form(None, description="专业"),
    auto_detect: bool = Form(True, description="自动识别元数据"),
):
    """上传文档到知识库，并立即建立向量索引。"""
    filename = file.filename or "未命名文件"
    file_ext = Path(filename).suffix.lower()

    if file_ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"不支持的文件类型: {file_ext or '未知'}")

    content = await file.read()
    if len(content) > MAX_UPLOAD_SIZE_MB * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"文件过大，单个文件不能超过 {MAX_UPLOAD_SIZE_MB}MB",
        )

    metadata = DocumentMetadata(
        doc_type=doc_type,
        student_level=student_level,
        college=college,
        major=major,
    )

    # 解析与 embedding 都是 CPU 密集操作，放线程池避免阻塞事件循环
    result = await asyncio.to_thread(
        KnowledgeBaseService.upload_document,
        file_content=content,
        filename=filename,
        metadata=metadata,
        auto_detect=auto_detect,
    )

    return {"status": "success", "data": result}


@router.post("/batch-import", summary="批量导入")
async def batch_import():
    """登记 knowledge_base 目录下的新文档，并重建向量索引。"""
    from ..services.scanner_service import get_scanner

    scan_result = await asyncio.to_thread(get_scanner().scan_and_index)
    index_result = await asyncio.to_thread(KnowledgeBaseService.reindex_all)

    return {
        "status": "success",
        "data": {
            "success": scan_result.get("success", 0),
            "failed": scan_result.get("failed", 0),
            "skipped": scan_result.get("skipped", 0),
            "total_files": scan_result.get("total_files", 0),
            "indexed_files": index_result.get("indexed_files", 0),
            "chunk_count": index_result.get("chunk_count", 0),
        },
    }


@router.post("/reindex", summary="重建向量索引")
async def reindex():
    """清空并重建整个知识库的向量索引，再用真实切块数回填文档表。

    只重建向量、不登记新文件；如果知识库目录里新增了文件，请使用 /batch-import。
    """
    result = await asyncio.to_thread(KnowledgeBaseService.reindex_all)
    return {"status": "success", "data": result}


@router.get("/documents", summary="获取文档列表")
async def get_documents(
    doc_type: str | None = None,
    student_level: str | None = None,
    college: str | None = None,
    status: str | None = None,
    limit: int = 50,
    offset: int = 0,
):
    """获取文档列表"""
    result = KnowledgeBaseService.get_documents(
        doc_type=doc_type,
        student_level=student_level,
        college=college,
        status=status,
        limit=limit,
        offset=offset,
    )
    return {"status": "success", "data": result}


@router.get("/documents/{doc_id}", summary="获取文档详情")
async def get_document(doc_id: int):
    """获取文档详情"""
    document = KnowledgeBaseService.get_document(doc_id)
    return {"status": "success", "data": document}


@router.put("/documents/{doc_id}", summary="更新文档")
async def update_document(
    doc_id: int,
    file: UploadFile | None = File(None, description="替换用的新文件（可选）"),
    doc_type: str | None = Form(None, description="文档类型"),
    student_level: str | None = Form(None, description="学生层次"),
    college: str | None = Form(None, description="学院"),
    major: str | None = Form(None, description="专业"),
    tags: str | None = Form(None, description="标签，逗号分隔"),
):
    """更新文档元数据或替换文件内容（替换文件会创建新版本并重建该文档的向量）。"""
    file_content: bytes | None = None
    filename: str | None = None

    if file is not None and file.filename:
        filename = file.filename
        file_ext = Path(filename).suffix.lower()
        if file_ext not in SUPPORTED_EXTENSIONS:
            raise HTTPException(status_code=400, detail=f"不支持的文件类型: {file_ext or '未知'}")

        file_content = await file.read()
        if len(file_content) > MAX_UPLOAD_SIZE_MB * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail=f"文件过大，单个文件不能超过 {MAX_UPLOAD_SIZE_MB}MB",
            )

    metadata = DocumentMetadata(
        doc_type=doc_type or "other",
        student_level=student_level or "all",
        college=college,
        major=major,
        tags=[tag.strip() for tag in (tags or "").split(",") if tag.strip()],
    )

    # 重新解析与 embedding 同样是 CPU 密集操作，放线程池避免阻塞事件循环
    result = await asyncio.to_thread(
        KnowledgeBaseService.update_document,
        doc_id=doc_id,
        file_content=file_content,
        filename=filename,
        metadata=metadata,
    )
    return {"status": "success", "data": result}


@router.delete("/documents/{doc_id}", summary="删除文档")
async def delete_document(doc_id: int):
    """删除文档（同时清理向量库中对应的切块）"""
    await asyncio.to_thread(KnowledgeBaseService.delete_document, doc_id)
    return {"status": "success", "message": "文档已删除"}


@router.get("/statistics", summary="获取统计信息")
async def get_statistics():
    """获取知识库统计"""
    stats = KnowledgeBaseService.get_statistics()
    return {"status": "success", "data": stats}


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
