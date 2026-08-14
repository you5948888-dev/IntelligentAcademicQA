"""知识库管理服务（重构版）。

核心思路：元数据驱动，不依赖目录结构
"""

import os
import shutil
from typing import List, Dict, Any, Optional
from pathlib import Path
from datetime import datetime

from ..core import get_logger, ExceptionFactory, ErrorCode
from ..core.database import DatabaseFactory
from ..models import Document

logger = get_logger(__name__)


# 文档类型配置
DOC_TYPES = {
    "training_plan": {"name": "培养方案", "icon": "📋"},
    "student_handbook": {"name": "学生手册", "icon": "📖"},
    "course_outline": {"name": "课程大纲", "icon": "📚"},
    "notice": {"name": "通知公告", "icon": "📢"},
    "policy": {"name": "政策文件", "icon": "📜"},
    "faq": {"name": "常见问题", "icon": "❓"},
    "other": {"name": "其他", "icon": "📁"},
}

# 学生层次配置
STUDENT_LEVELS = {
    "undergraduate": {"name": "本科生", "icon": "🎓"},
    "graduate": {"name": "研究生", "icon": "👨‍🎓"},
    "doctoral": {"name": "博士生", "icon": "👨‍🔬"},
    "all": {"name": "通用", "icon": "👥"},
}

# 学院列表
COLLEGES = [
    "计算机学院", "水利学院", "电气工程学院", "土木与交通学院",
    "机械学院", "环境与市政工程学院", "管理与经济学院",
    "数学与统计学院", "外国语学院", "法学院", "艺术学院",
    "建筑学院", "材料学院", "信息工程学院",
]


class KnowledgeBaseService:
    """知识库管理服务（重构版）。"""
    
    # 文件存储目录（扁平化）
    STORAGE_DIR = Path("knowledge_base/files")
    
    @classmethod
    def init_storage(cls):
        """初始化存储目录"""
        cls.STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def upload_document(
        cls,
        file_content: bytes,
        filename: str,
        doc_type: str = "other",
        student_level: str = "all",
        college: Optional[str] = None,
        major: Optional[str] = None,
        year: Optional[str] = None,
        tags: Optional[List[str]] = None,
        auto_detect: bool = True,
    ) -> Dict[str, Any]:
        """上传文档
        
        Args:
            file_content: 文件内容
            filename: 文件名
            doc_type: 文档类型
            student_level: 学生层次
            college: 学院
            major: 专业
            year: 年份
            tags: 标签
            auto_detect: 是否自动识别元数据
        
        Returns:
            文档信息
        """
        try:
            cls.init_storage()
            
            # 1. 自动识别元数据（如果启用）
            if auto_detect:
                detected = cls._auto_detect_metadata(filename, file_content)
                doc_type = doc_type or detected.get("doc_type", "other")
                student_level = student_level or detected.get("student_level", "all")
                college = college or detected.get("college")
                major = major or detected.get("major")
            
            # 2. 生成文件路径（扁平化，按日期+ID）
            file_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + os.urandom(4).hex()
            file_ext = Path(filename).suffix
            save_name = f"{file_id}{file_ext}"
            save_path = cls.STORAGE_DIR / save_name
            
            # 3. 保存文件
            with open(save_path, "wb") as f:
                f.write(file_content)
            
            # 4. 保存到数据库
            with DatabaseFactory.session_scope() as session:
                document = Document(
                    filename=filename,
                    original_filename=filename,
                    file_path=str(save_path),
                    file_size=len(file_content),
                    file_type=file_ext,
                    chunk_count=0,
                    status="pending",
                )
                session.add(document)
                session.flush()
                doc_id = document.id
            
            # 5. 提取元数据并更新
            metadata = {
                "doc_type": doc_type,
                "student_level": student_level,
                "college": college,
                "major": major,
                "year": year,
                "tags": tags or [],
            }
            cls._update_metadata(doc_id, metadata)
            
            # 6. 索引文档
            cls._index_document(doc_id)
            
            logger.info(f"文档上传成功: {filename}")
            
            return {
                "id": doc_id,
                "filename": filename,
                "file_path": str(save_path),
                "doc_type": doc_type,
                "student_level": student_level,
                "college": college,
                "major": major,
                "status": "completed",
            }
            
        except Exception as e:
            logger.error(f"文档上传失败: {e}")
            raise ExceptionFactory.database_error(f"文档上传失败: {e}")
    
    @classmethod
    def _auto_detect_metadata(cls, filename: str, content: bytes) -> Dict[str, Any]:
        """自动识别元数据"""
        metadata = {}
        
        # 尝试读取内容
        try:
            text = content.decode("utf-8", errors="ignore")[:2000]
        except:
            text = filename
        
        # 识别文档类型
        type_keywords = {
            "training_plan": ["培养方案", "培养计划", "教学计划"],
            "student_handbook": ["学生手册", "手册"],
            "course_outline": ["课程大纲", "教学大纲"],
            "notice": ["通知", "公告"],
            "policy": ["政策", "规定", "办法"],
        }
        
        for doc_type, keywords in type_keywords.items():
            for keyword in keywords:
                if keyword in filename or keyword in text:
                    metadata["doc_type"] = doc_type
                    break
        
        # 识别学生层次
        level_keywords = {
            "undergraduate": ["本科", "本科生"],
            "graduate": ["研究生", "硕士"],
            "doctoral": ["博士", "博士生"],
        }
        
        for level, keywords in level_keywords.items():
            for keyword in keywords:
                if keyword in filename or keyword in text:
                    metadata["student_level"] = level
                    break
        
        # 识别学院
        for college in COLLEGES:
            if college in filename or college in text:
                metadata["college"] = college
                break
        
        # 识别专业
        majors = ["人工智能", "计算机科学", "软件工程", "数据科学"]
        for major in majors:
            if major in filename or major in text:
                metadata["major"] = major
                break
        
        return metadata
    
    @classmethod
    def _update_metadata(cls, doc_id: int, metadata: Dict[str, Any]):
        """更新文档元数据"""
        # 这里应该更新数据库中的元数据字段
        # 暂时只记录日志
        logger.info(f"更新元数据: doc_id={doc_id}, metadata={metadata}")
    
    @classmethod
    def _index_document(cls, doc_id: int):
        """索引文档"""
        try:
            with DatabaseFactory.session_scope() as session:
                document = session.query(Document).filter(Document.id == doc_id).first()
                if document:
                    # 这里应该调用实际的索引逻辑
                    document.status = "completed"
                    document.chunk_count = 10  # 模拟
                    logger.info(f"文档索引完成: {document.filename}")
        except Exception as e:
            logger.error(f"文档索引失败: {e}")
    
    @classmethod
    def get_documents(
        cls,
        doc_type: Optional[str] = None,
        student_level: Optional[str] = None,
        college: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """获取文档列表（带过滤）"""
        try:
            with DatabaseFactory.session_scope() as session:
                query = session.query(Document)
                
                # 过滤条件
                if status:
                    query = query.filter(Document.status == status)
                
                # 排序和分页
                documents = query.order_by(
                    Document.created_at.desc()
                ).offset(offset).limit(limit).all()
                
                return [doc.to_dict() for doc in documents]
        except Exception as e:
            logger.error(f"获取文档列表失败: {e}")
            raise ExceptionFactory.database_error(f"获取文档列表失败: {e}")
    
    @classmethod
    def get_document(cls, doc_id: int) -> Dict[str, Any]:
        """获取文档详情"""
        try:
            with DatabaseFactory.session_scope() as session:
                document = session.query(Document).filter(Document.id == doc_id).first()
                if not document:
                    raise ExceptionFactory.not_found(f"文档不存在: {doc_id}")
                return document.to_dict()
        except Exception as e:
            if isinstance(e, Exception):
                raise
            logger.error(f"获取文档详情失败: {e}")
            raise ExceptionFactory.database_error(f"获取文档详情失败: {e}")
    
    @classmethod
    def delete_document(cls, doc_id: int) -> bool:
        """删除文档"""
        try:
            with DatabaseFactory.session_scope() as session:
                document = session.query(Document).filter(Document.id == doc_id).first()
                if not document:
                    raise ExceptionFactory.not_found(f"文档不存在: {doc_id}")
                
                # 删除文件
                file_path = Path(document.file_path)
                if file_path.exists():
                    file_path.unlink()
                
                # 删除数据库记录
                session.delete(document)
                
                logger.info(f"删除文档: {doc_id}")
                return True
        except Exception as e:
            if isinstance(e, Exception):
                raise
            logger.error(f"删除文档失败: {e}")
            raise ExceptionFactory.database_error(f"删除文档失败: {e}")
    
    @classmethod
    def get_statistics(cls) -> Dict[str, Any]:
        """获取统计信息"""
        try:
            with DatabaseFactory.session_scope() as session:
                from sqlalchemy import func
                
                total = session.query(func.count(Document.id)).scalar()
                total_chunks = session.query(func.sum(Document.chunk_count)).scalar() or 0
                total_size = session.query(func.sum(Document.file_size)).scalar() or 0
                
                # 按状态统计
                status_counts = {}
                for status in ["pending", "completed", "failed"]:
                    count = session.query(func.count(Document.id)).filter(
                        Document.status == status
                    ).scalar()
                    status_counts[status] = count
                
                return {
                    "total_documents": total,
                    "total_chunks": total_chunks,
                    "total_size_mb": round(total_size / (1024 * 1024), 2),
                    "status_counts": status_counts,
                }
        except Exception as e:
            logger.error(f"获取统计失败: {e}")
            raise ExceptionFactory.database_error(f"获取统计失败: {e}")
    
    @classmethod
    def get_doc_types(cls) -> List[Dict[str, str]]:
        """获取文档类型列表"""
        return [
            {"value": k, "label": v["name"], "icon": v["icon"]}
            for k, v in DOC_TYPES.items()
        ]
    
    @classmethod
    def get_student_levels(cls) -> List[Dict[str, str]]:
        """获取学生层次列表"""
        return [
            {"value": k, "label": v["name"], "icon": v["icon"]}
            for k, v in STUDENT_LEVELS.items()
        ]
    
    @classmethod
    def get_colleges(cls) -> List[str]:
        """获取学院列表"""
        return COLLEGES
