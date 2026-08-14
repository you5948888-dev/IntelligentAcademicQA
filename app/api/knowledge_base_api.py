"""知识库管理API。"""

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
    auto_detect: bool = Form(True, description="自动识别元数据"),
):
    """上传文档到知识库"""
    try:
        # 检查文件类型
        allowed = [".pdf", ".doc", ".docx", ".txt", ".md"]
        file_ext = "." + file.filename.split(".")[-1].lower()
        
        if file_ext not in allowed:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的文件类型: {file_ext}"
            )
        
        content = await file.read()
        
        result = KnowledgeBaseService.upload_document(
            file_content=content,
            filename=file.filename,
            doc_type=doc_type,
            student_level=student_level,
            college=college,
            major=major,
            auto_detect=auto_detect,
        )
        
        return {"status": "success", "data": result}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"上传失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/batch-import", summary="批量导入")
async def batch_import():
    """批量导入knowledge_base目录下的文档"""
    try:
        from pathlib import Path
        import shutil
        import uuid
        from datetime import datetime
        
        source_dir = Path("knowledge_base")
        target_dir = Path("knowledge_base/files")
        target_dir.mkdir(parents=True, exist_ok=True)
        
        supported = [".pdf", ".doc", ".docx", ".txt", ".md"]
        
        success = 0
        failed = 0
        skipped = 0
        
        for file_path in source_dir.rglob("*"):
            if not file_path.is_file():
                continue
            
            if "files" in file_path.parts:
                continue
            
            if file_path.suffix.lower() not in supported:
                skipped += 1
                continue
            
            try:
                # 读取文件
                with open(file_path, "rb") as f:
                    content = f.read()
                
                # 生成新文件名
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                random_id = uuid.uuid4().hex[:8]
                new_name = f"{timestamp}_{random_id}{file_path.suffix}"
                new_path = target_dir / new_name
                
                # 复制文件
                shutil.copy2(file_path, new_path)
                
                # 上传到知识库
                KnowledgeBaseService.upload_document(
                    file_content=content,
                    filename=file_path.name,
                    auto_detect=True,
                )
                
                success += 1
                
            except Exception as e:
                logger.error(f"导入失败 {file_path.name}: {e}")
                failed += 1
        
        return {
            "status": "success",
            "data": {
                "success": success,
                "failed": failed,
                "skipped": skipped,
            }
        }
        
    except Exception as e:
        logger.error(f"批量导入失败: {e}")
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
    """获取文档列表"""
    try:
        result = KnowledgeBaseService.get_documents(
            doc_type=doc_type,
            student_level=student_level,
            college=college,
            status=status,
            limit=limit,
            offset=offset,
        )
        return {"status": "success", "data": result}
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
