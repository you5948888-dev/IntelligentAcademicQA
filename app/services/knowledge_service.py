"""
知识库管理服务

功能：
1. 文档上传与处理
2. 文档分类与元数据提取
3. 文档索引管理
4. 知识库统计
"""

import os
import shutil
from typing import List, Dict, Any, Optional
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass
from enum import Enum

from ..core import get_logger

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


# 文档类型关键词映射
DOC_TYPE_KEYWORDS = {
    DocumentType.TRAINING_PLAN: ["培养方案", "培养计划", "教学计划"],
    DocumentType.STUDENT_HANDBOOK: ["学生手册", "手册"],
    DocumentType.COURSE_OUTLINE: ["课程大纲", "教学大纲", "课程介绍"],
    DocumentType.NOTICE: ["通知", "公告"],
    DocumentType.POLICY: ["政策", "规定", "办法", "条例"],
    DocumentType.FAQ: ["常见问题", "FAQ", "问题解答"],
}

# 学院列表
COLLEGES = [
    "计算机学院", "水利学院", "电气工程学院", "土木与交通学院",
    "机械学院", "环境与市政工程学院", "管理与经济学院",
    "数学与统计学院", "外国语学院", "法学院", "艺术学院",
    "建筑学院", "材料学院", "地球科学与工程学院",
    "测绘与地理信息学院", "能源与动力工程学院", "公共管理学院",
    "信息工程学院", "水资源学院",
]

# 学生层次关键词
LEVEL_KEYWORDS = {
    StudentLevel.UNDERGRADUATE: ["本科", "本科生", "学士"],
    StudentLevel.GRADUATE: ["研究生", "硕士", "硕士研究生"],
    StudentLevel.DOCTORAL: ["博士", "博士生", "博士研究生"],
}


@dataclass
class DocumentInfo:
    """文档信息"""
    id: str
    filename: str
    original_filename: str
    file_path: str
    file_size: int
    file_type: str
    doc_type: DocumentType
    student_level: StudentLevel
    college: Optional[str]
    major: Optional[str]
    chunk_count: int
    status: str  # pending, processing, completed, failed
    created_at: datetime
    updated_at: datetime


class KnowledgeBaseService:
    """知识库管理服务"""
    
    def __init__(self, base_dir: str = "knowledge_base"):
        """初始化"""
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.logger = get_logger("knowledge_base")
        
        # 文档记录（实际应存储在数据库）
        self.documents: Dict[str, DocumentInfo] = {}
    
    def upload_document(
        self,
        file_content: bytes,
        filename: str,
        doc_type: Optional[str] = None,
        student_level: Optional[str] = None,
        college: Optional[str] = None,
        major: Optional[str] = None,
    ) -> Dict[str, Any]:
        """上传文档
        
        Args:
            file_content: 文件内容
            filename: 文件名
            doc_type: 文档类型（可选，自动识别）
            student_level: 学生层次（可选，自动识别）
            college: 学院（可选，自动识别）
            major: 专业（可选，自动识别）
        
        Returns:
            文档信息
        """
        try:
            # 1. 生成文件ID
            import uuid
            file_id = str(uuid.uuid4())[:8]
            
            # 2. 确定保存路径
            save_path = self._get_save_path(
                filename, doc_type, student_level, college
            )
            save_path.parent.mkdir(parents=True, exist_ok=True)
            
            # 3. 保存文件
            with open(save_path, "wb") as f:
                f.write(file_content)
            
            # 4. 自动识别文档类型和元数据
            content_preview = self._read_preview(save_path)
            detected_type = doc_type or self._detect_doc_type(filename, content_preview)
            detected_level = student_level or self._detect_student_level(filename, content_preview)
            detected_college = college or self._detect_college(filename, content_preview)
            detected_major = major or self._detect_major(filename, content_preview)
            
            # 5. 创建文档记录
            doc_info = DocumentInfo(
                id=file_id,
                filename=save_path.name,
                original_filename=filename,
                file_path=str(save_path),
                file_size=len(file_content),
                file_type=save_path.suffix,
                doc_type=DocumentType(detected_type),
                student_level=StudentLevel(detected_level),
                college=detected_college,
                major=detected_major,
                chunk_count=0,
                status="pending",
                created_at=datetime.now(),
                updated_at=datetime.now(),
            )
            
            self.documents[file_id] = doc_info
            
            # 6. 异步处理索引（这里简化为同步）
            self._index_document(file_id)
            
            self.logger.info(f"文档上传成功: {filename} -> {save_path}")
            
            return {
                "id": file_id,
                "filename": filename,
                "save_path": str(save_path),
                "doc_type": detected_type,
                "student_level": detected_level,
                "college": detected_college,
                "major": detected_major,
                "status": "completed",
            }
            
        except Exception as e:
            self.logger.error(f"文档上传失败: {e}")
            raise
    
    def _get_save_path(
        self,
        filename: str,
        doc_type: Optional[str],
        student_level: Optional[str],
        college: Optional[str],
    ) -> Path:
        """获取保存路径"""
        # 构建目录结构
        parts = []
        
        # 文档类型
        type_dir = {
            "training_plan": "培养方案",
            "student_handbook": "学生手册",
            "course_outline": "课程大纲",
            "notice": "通知公告",
            "policy": "政策文件",
            "faq": "常见问题",
        }.get(doc_type, "其他")
        parts.append(type_dir)
        
        # 学生层次
        level_dir = {
            "undergraduate": "本科生",
            "graduate": "研究生",
            "doctoral": "博士生",
        }.get(student_level, "通用")
        parts.append(level_dir)
        
        # 学院
        if college:
            parts.append(college)
        
        # 构建完整路径
        dir_path = self.base_dir / "/".join(parts)
        return dir_path / filename
    
    def _read_preview(self, file_path: Path, max_chars: int = 1000) -> str:
        """读取文件预览"""
        try:
            suffix = file_path.suffix.lower()
            
            if suffix in [".txt", ".md"]:
                with open(file_path, "r", encoding="utf-8") as f:
                    return f.read(max_chars)
            elif suffix == ".pdf":
                # 简化处理，实际需要使用pdfplumber等
                return ""
            elif suffix in [".doc", ".docx"]:
                # 简化处理，实际需要使用python-docx
                return ""
            else:
                return ""
        except Exception:
            return ""
    
    def _detect_doc_type(self, filename: str, content: str) -> str:
        """检测文档类型"""
        text = filename + content
        
        for doc_type, keywords in DOC_TYPE_KEYWORDS.items():
            for keyword in keywords:
                if keyword in text:
                    return doc_type.value
        
        return DocumentType.OTHER.value
    
    def _detect_student_level(self, filename: str, content: str) -> str:
        """检测学生层次"""
        text = filename + content
        
        for level, keywords in LEVEL_KEYWORDS.items():
            for keyword in keywords:
                if keyword in text:
                    return level.value
        
        return StudentLevel.ALL.value
    
    def _detect_college(self, filename: str, content: str) -> Optional[str]:
        """检测学院"""
        text = filename + content
        
        for college in COLLEGES:
            if college in text:
                return college
        
        return None
    
    def _detect_major(self, filename: str, content: str) -> Optional[str]:
        """检测专业"""
        majors = ["人工智能", "计算机科学", "软件工程", "数据科学"]
        text = filename + content
        
        for major in majors:
            if major in text:
                return major
        
        return None
    
    def _index_document(self, file_id: str) -> None:
        """索引文档"""
        doc = self.documents.get(file_id)
        if not doc:
            return
        
        try:
            # 这里应该调用实际的索引逻辑
            # 暂时只更新状态
            doc.status = "completed"
            doc.chunk_count = 10  # 模拟
            doc.updated_at = datetime.now()
            
            self.logger.info(f"文档索引完成: {doc.filename}")
            
        except Exception as e:
            doc.status = "failed"
            self.logger.error(f"文档索引失败: {e}")
    
    def list_documents(
        self,
        doc_type: Optional[str] = None,
        student_level: Optional[str] = None,
        college: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """列出文档"""
        docs = list(self.documents.values())
        
        # 过滤
        if doc_type:
            docs = [d for d in docs if d.doc_type.value == doc_type]
        if student_level:
            docs = [d for d in docs if d.student_level.value == student_level]
        if college:
            docs = [d for d in docs if d.college == college]
        
        # 排序
        docs.sort(key=lambda x: x.created_at, reverse=True)
        
        # 分页
        docs = docs[offset:offset + limit]
        
        return [self._doc_to_dict(d) for d in docs]
    
    def get_document(self, file_id: str) -> Optional[Dict[str, Any]]:
        """获取文档详情"""
        doc = self.documents.get(file_id)
        if not doc:
            return None
        return self._doc_to_dict(doc)
    
    def delete_document(self, file_id: str) -> bool:
        """删除文档"""
        doc = self.documents.get(file_id)
        if not doc:
            return False
        
        try:
            # 删除文件
            file_path = Path(doc.file_path)
            if file_path.exists():
                file_path.unlink()
            
            # 删除记录
            del self.documents[file_id]
            
            self.logger.info(f"文档删除成功: {doc.filename}")
            return True
            
        except Exception as e:
            self.logger.error(f"文档删除失败: {e}")
            return False
    
    def reindex_document(self, file_id: str) -> bool:
        """重新索引文档"""
        doc = self.documents.get(file_id)
        if not doc:
            return False
        
        try:
            doc.status = "processing"
            doc.updated_at = datetime.now()
            
            # 重新索引
            self._index_document(file_id)
            
            return True
            
        except Exception as e:
            self.logger.error(f"重新索引失败: {e}")
            return False
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取知识库统计"""
        docs = list(self.documents.values())
        
        # 按类型统计
        type_counts = {}
        for doc in docs:
            type_name = doc.doc_type.value
            type_counts[type_name] = type_counts.get(type_name, 0) + 1
        
        # 按层次统计
        level_counts = {}
        for doc in docs:
            level_name = doc.student_level.value
            level_counts[level_name] = level_counts.get(level_name, 0) + 1
        
        # 按学院统计
        college_counts = {}
        for doc in docs:
            if doc.college:
                college_counts[doc.college] = college_counts.get(doc.college, 0) + 1
        
        # 按状态统计
        status_counts = {}
        for doc in docs:
            status_counts[doc.status] = status_counts.get(doc.status, 0) + 1
        
        return {
            "total_documents": len(docs),
            "total_chunks": sum(d.chunk_count for d in docs),
            "by_type": type_counts,
            "by_level": level_counts,
            "by_college": college_counts,
            "by_status": status_counts,
        }
    
    def _doc_to_dict(self, doc: DocumentInfo) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "id": doc.id,
            "filename": doc.original_filename,
            "file_path": doc.file_path,
            "file_size": doc.file_size,
            "file_type": doc.file_type,
            "doc_type": doc.doc_type.value,
            "student_level": doc.student_level.value,
            "college": doc.college,
            "major": doc.major,
            "chunk_count": doc.chunk_count,
            "status": doc.status,
            "created_at": doc.created_at.isoformat(),
            "updated_at": doc.updated_at.isoformat(),
        }


# 全局实例
knowledge_base_service = KnowledgeBaseService()


# 便捷函数
def upload_document(
    file_content: bytes,
    filename: str,
    **kwargs,
) -> Dict[str, Any]:
    """上传文档"""
    return knowledge_base_service.upload_document(file_content, filename, **kwargs)


def list_documents(**kwargs) -> List[Dict[str, Any]]:
    """列出文档"""
    return knowledge_base_service.list_documents(**kwargs)


def get_document(file_id: str) -> Optional[Dict[str, Any]]:
    """获取文档"""
    return knowledge_base_service.get_document(file_id)


def delete_document(file_id: str) -> bool:
    """删除文档"""
    return knowledge_base_service.delete_document(file_id)


def get_statistics() -> Dict[str, Any]:
    """获取统计"""
    return knowledge_base_service.get_statistics()
