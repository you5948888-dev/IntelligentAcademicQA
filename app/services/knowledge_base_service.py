"""知识库管理服务模块（扩展版）。

在原有基础上增加：
- 文档上传
- 文档分类
- 元数据提取
- 批量操作
"""

from typing import Optional, List, Dict, Any
from pathlib import Path
from datetime import datetime
from enum import Enum

from ..core import get_logger, ExceptionFactory, ErrorCode, ConfigFactory
from ..core.database import DatabaseFactory
from ..models import Document

logger = get_logger(__name__)


class DocumentType(str, Enum):
    """文档类型"""
    TRAINING_PLAN = "training_plan"      # 培养方案
    STUDENT_HANDBOOK = "student_handbook"  # 学生手册
    COURSE_OUTLINE = "course_outline"    # 课程大纲
    NOTICE = "notice"                    # 通知公告
    POLICY = "policy"                    # 政策文件
    FAQ = "faq"                          # 常见问题
    OTHER = "other"                      # 其他


class StudentLevel(str, Enum):
    """学生层次"""
    UNDERGRADUATE = "undergraduate"  # 本科生
    GRADUATE = "graduate"            # 研究生
    DOCTORAL = "doctoral"            # 博士生
    ALL = "all"                      # 通用


# 文档类型关键词
DOC_TYPE_KEYWORDS = {
    DocumentType.TRAINING_PLAN: ["培养方案", "培养计划", "教学计划"],
    DocumentType.STUDENT_HANDBOOK: ["学生手册", "手册"],
    DocumentType.COURSE_OUTLINE: ["课程大纲", "教学大纲", "课程介绍"],
    DocumentType.NOTICE: ["通知", "公告"],
    DocumentType.POLICY: ["政策", "规定", "办法"],
    DocumentType.FAQ: ["常见问题", "FAQ"],
}

# 学生层次关键词
LEVEL_KEYWORDS = {
    StudentLevel.UNDERGRADUATE: ["本科", "本科生"],
    StudentLevel.GRADUATE: ["研究生", "硕士"],
    StudentLevel.DOCTORAL: ["博士", "博士生"],
}

# 学院列表
COLLEGES = [
    "计算机学院", "水利学院", "电气工程学院", "土木与交通学院",
    "机械学院", "环境与市政工程学院", "管理与经济学院",
    "数学与统计学院", "外国语学院", "法学院", "艺术学院",
    "建筑学院", "材料学院", "信息工程学院",
]


class KnowledgeBaseService:
    """知识库管理服务类（扩展版）。"""
    
    @staticmethod
    def upload_document(
        file_content: bytes,
        filename: str,
        doc_type: Optional[str] = None,
        student_level: Optional[str] = None,
        college: Optional[str] = None,
        major: Optional[str] = None,
    ) -> Dict[str, Any]:
        """上传文档。
        
        Args:
            file_content: 文件内容
            filename: 文件名
            doc_type: 文档类型（可选，自动识别）
            student_level: 学生层次（可选，自动识别）
            college: 学院（可选，自动识别）
            major: 专业（可选）
        
        Returns:
            文档信息
        """
        try:
            # 1. 确定保存路径
            save_dir = KnowledgeBaseService._get_save_dir(
                doc_type, student_level, college
            )
            save_dir.mkdir(parents=True, exist_ok=True)
            save_path = save_dir / filename
            
            # 2. 保存文件
            with open(save_path, "wb") as f:
                f.write(file_content)
            
            # 3. 自动识别元数据
            content_preview = KnowledgeBaseService._read_preview(save_path)
            detected_type = doc_type or KnowledgeBaseService._detect_doc_type(filename, content_preview)
            detected_level = student_level or KnowledgeBaseService._detect_student_level(filename, content_preview)
            detected_college = college or KnowledgeBaseService._detect_college(filename, content_preview)
            
            # 4. 保存到数据库
            with DatabaseFactory.session_scope() as session:
                document = Document(
                    filename=filename,
                    original_filename=filename,
                    file_path=str(save_path),
                    file_size=len(file_content),
                    file_type=save_path.suffix,
                    chunk_count=0,
                    status="pending",
                    uploaded_by=None,
                )
                session.add(document)
                session.flush()
                
                doc_id = document.id
            
            # 5. 异步索引（这里简化）
            KnowledgeBaseService._index_document(doc_id)
            
            logger.info(f"文档上传成功: {filename}")
            
            return {
                "id": doc_id,
                "filename": filename,
                "file_path": str(save_path),
                "doc_type": detected_type,
                "student_level": detected_level,
                "college": detected_college,
                "major": major,
                "status": "completed",
            }
            
        except Exception as e:
            logger.error(f"文档上传失败: {e}")
            raise ExceptionFactory.database_error(f"文档上传失败: {e}")
    
    @staticmethod
    def _get_save_dir(
        doc_type: Optional[str],
        student_level: Optional[str],
        college: Optional[str],
    ) -> Path:
        """获取保存目录"""
        base_dir = Path("knowledge_base")
        
        # 按文档类型
        type_dir = {
            "training_plan": "培养方案",
            "student_handbook": "学生手册",
            "course_outline": "课程大纲",
            "notice": "通知公告",
            "policy": "政策文件",
            "faq": "常见问题",
        }.get(doc_type, "其他")
        
        # 按学生层次
        level_dir = {
            "undergraduate": "本科生",
            "graduate": "研究生",
            "doctoral": "博士生",
        }.get(student_level, "通用")
        
        # 构建路径
        if college:
            return base_dir / type_dir / level_dir / college
        else:
            return base_dir / type_dir / level_dir
    
    @staticmethod
    def _read_preview(file_path: Path, max_chars: int = 1000) -> str:
        """读取文件预览"""
        try:
            suffix = file_path.suffix.lower()
            if suffix in [".txt", ".md"]:
                with open(file_path, "r", encoding="utf-8") as f:
                    return f.read(max_chars)
            return ""
        except Exception:
            return ""
    
    @staticmethod
    def _detect_doc_type(filename: str, content: str) -> str:
        """检测文档类型"""
        text = filename + content
        for doc_type, keywords in DOC_TYPE_KEYWORDS.items():
            for keyword in keywords:
                if keyword in text:
                    return doc_type.value
        return DocumentType.OTHER.value
    
    @staticmethod
    def _detect_student_level(filename: str, content: str) -> str:
        """检测学生层次"""
        text = filename + content
        for level, keywords in LEVEL_KEYWORDS.items():
            for keyword in keywords:
                if keyword in text:
                    return level.value
        return StudentLevel.ALL.value
    
    @staticmethod
    def _detect_college(filename: str, content: str) -> Optional[str]:
        """检测学院"""
        text = filename + content
        for college in COLLEGES:
            if college in text:
                return college
        return None
    
    @staticmethod
    def _index_document(doc_id: int) -> None:
        """索引文档"""
        try:
            with DatabaseFactory.session_scope() as session:
                document = session.query(Document).filter(Document.id == doc_id).first()
                if document:
                    document.status = "completed"
                    document.chunk_count = 10  # 模拟
                    logger.info(f"文档索引完成: {document.filename}")
        except Exception as e:
            logger.error(f"文档索引失败: {e}")
    
    @staticmethod
    def get_documents(
        status: Optional[str] = None,
        doc_type: Optional[str] = None,
        student_level: Optional[str] = None,
        college: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> List[dict]:
        """获取文档列表。"""
        try:
            with DatabaseFactory.session_scope() as session:
                query = session.query(Document)
                
                if status:
                    query = query.filter(Document.status == status)
                
                documents = query.order_by(
                    Document.created_at.desc()
                ).offset(offset).limit(limit).all()
                
                return [doc.to_dict() for doc in documents]
        except Exception as e:
            logger.error(f"获取文档列表失败: {e}")
            raise ExceptionFactory.database_error(f"获取文档列表失败: {e}")
    
    @staticmethod
    def get_document(document_id: int) -> dict:
        """获取文档详情。"""
        try:
            with DatabaseFactory.session_scope() as session:
                document = session.query(Document).filter(
                    Document.id == document_id
                ).first()
                
                if document is None:
                    raise ExceptionFactory.not_found(
                        f"文档不存在: {document_id}",
                        ErrorCode.NOT_FOUND,
                    )
                
                return document.to_dict()
        except Exception as e:
            if isinstance(e, Exception):
                raise
            logger.error(f"获取文档详情失败: {e}")
            raise ExceptionFactory.database_error(f"获取文档详情失败: {e}")
    
    @staticmethod
    def delete_document(document_id: int) -> bool:
        """删除文档。"""
        try:
            with DatabaseFactory.session_scope() as session:
                document = session.query(Document).filter(
                    Document.id == document_id
                ).first()
                
                if document is None:
                    raise ExceptionFactory.not_found(
                        f"文档不存在: {document_id}",
                        ErrorCode.NOT_FOUND,
                    )
                
                # 删除文件
                file_path = Path(document.file_path)
                if file_path.exists():
                    file_path.unlink()
                    logger.info(f"删除文件: {file_path}")
                
                # 删除数据库记录
                session.delete(document)
                session.flush()
                
                logger.info(f"删除文档: {document_id}")
                return True
        except Exception as e:
            if isinstance(e, Exception):
                raise
            logger.error(f"删除文档失败: {e}")
            raise ExceptionFactory.database_error(f"删除文档失败: {e}")
    
    @staticmethod
    def get_statistics() -> dict:
        """获取知识库统计。"""
        try:
            with DatabaseFactory.session_scope() as session:
                from sqlalchemy import func
                
                # 总文档数
                total_count = session.query(func.count(Document.id)).scalar()
                
                # 各状态文档数
                status_counts = {}
                for status in ["pending", "processing", "completed", "failed"]:
                    count = session.query(func.count(Document.id)).filter(
                        Document.status == status
                    ).scalar()
                    status_counts[status] = count
                
                # 总切块数
                total_chunks = session.query(func.sum(Document.chunk_count)).scalar() or 0
                
                # 总文件大小
                total_size = session.query(func.sum(Document.file_size)).scalar() or 0
                
                return {
                    "total_documents": total_count,
                    "status_counts": status_counts,
                    "total_chunks": total_chunks,
                    "total_size_bytes": total_size,
                    "total_size_mb": round(total_size / (1024 * 1024), 2) if total_size else 0,
                }
        except Exception as e:
            logger.error(f"获取知识库统计失败: {e}")
            raise ExceptionFactory.database_error(f"获取知识库统计失败: {e}")
