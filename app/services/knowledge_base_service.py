"""知识库管理服务模块。

提供知识库管理功能：
- 文档列表
- 文档详情
- 文档删除
- 重建索引
"""

from typing import Optional, List
from pathlib import Path

from ..core import get_logger, ExceptionFactory, ErrorCode, ConfigFactory
from ..core.database import DatabaseFactory
from ..models import Document

logger = get_logger(__name__)


class KnowledgeBaseService:
    """知识库管理服务类。"""
    
    @staticmethod
    def get_documents(
        status: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> List[dict]:
        """获取文档列表。
        
        Args:
            status: 文档状态过滤（pending/processing/completed/failed）
            limit: 返回数量限制
            offset: 偏移量
            
        Returns:
            文档列表
        """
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
        """获取文档详情。
        
        Args:
            document_id: 文档ID
            
        Returns:
            文档详情
        """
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
        """删除文档。
        
        Args:
            document_id: 文档ID
            
        Returns:
            是否成功
        """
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
        """获取知识库统计。
        
        Returns:
            统计数据
        """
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
