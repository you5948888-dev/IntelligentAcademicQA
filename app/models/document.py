"""文档模型。"""

from datetime import datetime
from typing import Optional

from sqlalchemy import Column, Integer, String, DateTime, Boolean, Text, Float, ForeignKey
from sqlalchemy.orm import relationship

from ..core.database import Base


class Document(Base):
    """文档表。"""

    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, autoincrement=True)
    filename = Column(String(255), nullable=False, index=True)
    original_filename = Column(String(255), nullable=False)
    file_path = Column(String(500), nullable=False)
    file_size = Column(Integer, nullable=True)  # 文件大小（字节）
    file_type = Column(String(50), nullable=True)  # 文件类型
    doc_type = Column(String(50), nullable=True)  # 文档类型（培养方案等）
    student_level = Column(String(20), nullable=True)  # 学生层次
    college = Column(String(100), nullable=True)  # 学院
    major = Column(String(100), nullable=True)  # 专业
    tags = Column(String(500), nullable=True)  # 标签（逗号分隔）
    chunk_count = Column(Integer, default=0)  # 切块数量
    status = Column(String(20), default="pending")  # pending, processing, completed, failed
    error_message = Column(Text, nullable=True)
    uploaded_by = Column(Integer, nullable=True)  # 上传用户ID
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # 关系
    feedbacks = relationship("Feedback", back_populates="document", lazy="dynamic")

    def __repr__(self):
        return f"<Document(id={self.id}, filename='{self.filename}')>"

    def to_dict(self):
        """转换为字典。"""
        return {
            "id": self.id,
            "filename": self.filename,
            "original_filename": self.original_filename,
            "file_path": self.file_path,
            "file_size": self.file_size,
            "file_type": self.file_type,
            "doc_type": self.doc_type,
            "student_level": self.student_level,
            "college": self.college,
            "major": self.major,
            "tags": self.tags.split(",") if self.tags else [],
            "chunk_count": self.chunk_count,
            "status": self.status,
            "error_message": self.error_message,
            "uploaded_by": self.uploaded_by,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class Feedback(Base):
    """反馈表。"""

    __tablename__ = "feedbacks"

    id = Column(Integer, primary_key=True, autoincrement=True)
    message_id = Column(Integer, nullable=True, index=True)  # 关联的消息ID
    document_id = Column(Integer, ForeignKey("documents.id"), nullable=True, index=True)
    user_id = Column(Integer, nullable=True, index=True)
    rating = Column(Integer, nullable=True)  # 1-5评分
    comment = Column(Text, nullable=True)  # 评论
    feedback_type = Column(String(20), default="rating")  # rating, correction, suggestion
    created_at = Column(DateTime, default=datetime.utcnow)

    # 关系
    document = relationship("Document", back_populates="feedbacks")

    def __repr__(self):
        return f"<Feedback(id={self.id}, rating={self.rating})>"

    def to_dict(self):
        """转换为字典。"""
        return {
            "id": self.id,
            "message_id": self.message_id,
            "document_id": self.document_id,
            "user_id": self.user_id,
            "rating": self.rating,
            "comment": self.comment,
            "feedback_type": self.feedback_type,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
