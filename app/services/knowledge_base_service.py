"""企业级知识库服务。

遵循业界最佳实践：
- 元数据驱动
- 标签系统
- 版本控制
- 全文检索
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Dict, List

from ..core import ExceptionFactory, get_logger
from ..core.database import DatabaseFactory

logger = get_logger(__name__)


# ============================================================
# 数据模型
# ============================================================


class DocumentStatus(StrEnum):
    """文档状态"""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    ARCHIVED = "archived"


class DocumentType(StrEnum):
    """文档类型"""

    TRAINING_PLAN = "training_plan"
    STUDENT_HANDBOOK = "student_handbook"
    COURSE_OUTLINE = "course_outline"
    NOTICE = "notice"
    POLICY = "policy"
    FAQ = "faq"
    OTHER = "other"


@dataclass
class DocumentMetadata:
    """文档元数据"""

    # 基础信息
    doc_type: str = "other"
    student_level: str = "all"
    college: str | None = None
    major: str | None = None
    year: str | None = None

    # 标签
    tags: List[str] = field(default_factory=list)

    # 版本
    version: int = 1
    parent_id: int | None = None

    # 权限
    visibility: str = "public"  # public, private, restricted
    owner_id: int | None = None


@dataclass
class DocumentVersion:
    """文档版本"""

    version: int
    file_path: str
    file_size: int
    created_at: datetime
    created_by: int | None
    comment: str = ""


# ============================================================
# 知识库服务
# ============================================================


class KnowledgeBaseService:
    """企业级知识库服务"""

    # 文件存储目录
    STORAGE_DIR = Path("data/knowledge_base")

    @classmethod
    def init_storage(cls):
        """初始化存储"""
        cls.STORAGE_DIR.mkdir(parents=True, exist_ok=True)
        (cls.STORAGE_DIR / "files").mkdir(exist_ok=True)
        (cls.STORAGE_DIR / "versions").mkdir(exist_ok=True)
        cls._ensure_metadata_columns()

    @classmethod
    def _ensure_metadata_columns(cls):
        """幂等迁移：为旧数据库的 documents 表补齐元数据列。"""
        try:
            from sqlalchemy import inspect as sa_inspect
            from sqlalchemy import text

            engine = DatabaseFactory.get_engine()
            inspector = sa_inspect(engine)
            if "documents" not in inspector.get_table_names():
                return

            existing = {col["name"] for col in inspector.get_columns("documents")}
            missing = {
                "doc_type": "VARCHAR(50)",
                "student_level": "VARCHAR(20)",
                "college": "VARCHAR(100)",
                "major": "VARCHAR(100)",
                "tags": "VARCHAR(500)",
            }
            pending = {name: typ for name, typ in missing.items() if name not in existing}
            if not pending:
                return

            with engine.begin() as conn:
                for name, typ in pending.items():
                    conn.execute(text(f"ALTER TABLE documents ADD COLUMN {name} {typ}"))
            logger.info(f"已为 documents 表补齐元数据列: {', '.join(pending)}")
        except Exception as e:
            logger.error(f"检查元数据列失败: {e}")

    # ============================================================
    # 文档管理
    # ============================================================

    @classmethod
    def upload_document(
        cls,
        file_content: bytes,
        filename: str,
        metadata: DocumentMetadata | None = None,
        auto_detect: bool = True,
    ) -> Dict[str, Any]:
        """上传文档

        Args:
            file_content: 文件内容
            filename: 文件名
            metadata: 元数据
            auto_detect: 自动识别元数据

        Returns:
            文档信息
        """
        try:
            cls.init_storage()

            # 1. 自动识别元数据
            if metadata is None:
                metadata = DocumentMetadata()

            if auto_detect:
                detected = cls._auto_detect_metadata(filename, file_content)
                # 合并元数据
                if not metadata.doc_type or metadata.doc_type == "other":
                    metadata.doc_type = detected.get("doc_type", "other")
                if not metadata.student_level or metadata.student_level == "all":
                    metadata.student_level = detected.get("student_level", "all")
                if not metadata.college:
                    metadata.college = detected.get("college")
                if not metadata.major:
                    metadata.major = detected.get("major")

            # 2. 生成文件ID和路径
            file_id = cls._generate_file_id()
            file_ext = Path(filename).suffix
            stored_name = f"{file_id}{file_ext}"
            file_path = cls.STORAGE_DIR / "files" / stored_name

            # 3. 保存文件
            with open(file_path, "wb") as f:
                f.write(file_content)

            # 4. 保存到数据库
            doc_id = cls._save_to_database(
                filename=filename,
                file_path=str(file_path),
                file_size=len(file_content),
                file_type=file_ext,
                metadata=metadata,
            )

            # 5. 创建初始版本
            cls._create_version(doc_id, file_path, len(file_content))

            # 6. 异步索引
            cls._index_document(doc_id)

            logger.info(f"文档上传成功: {filename}")

            return {
                "id": doc_id,
                "filename": filename,
                "file_path": str(file_path),
                "doc_type": metadata.doc_type,
                "student_level": metadata.student_level,
                "college": metadata.college,
                "major": metadata.major,
                "tags": metadata.tags,
                "version": 1,
                "status": "completed",
            }

        except Exception as e:
            logger.error(f"文档上传失败: {e}")
            raise ExceptionFactory.database_error(f"文档上传失败: {e}") from e

    @classmethod
    def update_document(
        cls,
        doc_id: int,
        file_content: bytes | None = None,
        filename: str | None = None,
        metadata: DocumentMetadata | None = None,
    ) -> Dict[str, Any]:
        """更新文档（创建新版本）"""
        try:
            cls.init_storage()

            with DatabaseFactory.session_scope() as session:
                from ..models import Document

                document = session.query(Document).filter(Document.id == doc_id).first()
                if not document:
                    raise ExceptionFactory.not_found(f"文档不存在: {doc_id}")

                # 更新元数据
                if metadata:
                    cls._update_metadata(doc_id, metadata)

                # 如果有新文件，创建新版本
                if file_content:
                    # 保存新文件
                    file_id = cls._generate_file_id()
                    file_ext = Path(filename or document.filename).suffix
                    stored_name = f"{file_id}{file_ext}"
                    file_path = cls.STORAGE_DIR / "files" / stored_name

                    with open(file_path, "wb") as f:
                        f.write(file_content)

                    # 更新数据库
                    document.file_path = str(file_path)
                    document.file_size = len(file_content)
                    if filename:
                        document.filename = filename

                    # 创建新版本
                    version = cls._get_latest_version(doc_id) + 1
                    cls._create_version(doc_id, file_path, len(file_content), version)

                    document.updated_at = datetime.now()

                return document.to_dict()

        except Exception as e:
            if isinstance(e, Exception):
                raise
            logger.error(f"更新文档失败: {e}")
            raise ExceptionFactory.database_error(f"更新文档失败: {e}") from e

    @classmethod
    def delete_document(cls, doc_id: int, soft_delete: bool = True) -> bool:
        """删除文档

        Args:
            doc_id: 文档ID
            soft_delete: 软删除（标记为归档）
        """
        try:
            with DatabaseFactory.session_scope() as session:
                from ..models import Document

                document = session.query(Document).filter(Document.id == doc_id).first()
                if not document:
                    raise ExceptionFactory.not_found(f"文档不存在: {doc_id}")

                if soft_delete:
                    # 软删除
                    document.status = DocumentStatus.ARCHIVED.value
                    logger.info(f"文档已归档: {doc_id}")
                else:
                    # 硬删除
                    file_path = Path(document.file_path)
                    if file_path.exists():
                        file_path.unlink()
                    session.delete(document)
                    logger.info(f"文档已删除: {doc_id}")

                return True

        except Exception as e:
            if isinstance(e, Exception):
                raise
            logger.error(f"删除文档失败: {e}")
            raise ExceptionFactory.database_error(f"删除文档失败: {e}") from e

    # ============================================================
    # 查询和过滤
    # ============================================================

    @classmethod
    def get_documents(
        cls,
        doc_type: str | None = None,
        student_level: str | None = None,
        college: str | None = None,
        major: str | None = None,
        tags: List[str] | None = None,
        status: str | None = None,
        search: str | None = None,
        limit: int = 50,
        offset: int = 0,
        sort_by: str = "created_at",
        sort_order: str = "desc",
    ) -> Dict[str, Any]:
        """获取文档列表（支持多维度过滤）"""
        try:
            cls._ensure_metadata_columns()

            with DatabaseFactory.session_scope() as session:
                from sqlalchemy import or_

                from ..models import Document

                query = session.query(Document)

                # 过滤条件
                if status:
                    query = query.filter(Document.status == status)
                else:
                    # 默认排除归档
                    query = query.filter(Document.status != DocumentStatus.ARCHIVED.value)

                # 元数据过滤
                if doc_type:
                    query = query.filter(Document.doc_type == doc_type)
                if student_level:
                    query = query.filter(Document.student_level == student_level)
                if college:
                    query = query.filter(Document.college == college)
                if major:
                    query = query.filter(Document.major == major)
                if tags:
                    for tag in tags:
                        query = query.filter(Document.tags.ilike(f"%{tag}%"))

                # 全文搜索（简单实现）
                if search:
                    search_filter = or_(
                        Document.filename.ilike(f"%{search}%"),
                        Document.original_filename.ilike(f"%{search}%"),
                    )
                    query = query.filter(search_filter)

                # 排序
                if sort_order == "desc":
                    query = query.order_by(getattr(Document, sort_by).desc())
                else:
                    query = query.order_by(getattr(Document, sort_by).asc())

                # 总数
                total = query.count()

                # 分页
                documents = query.offset(offset).limit(limit).all()

                return {
                    "total": total,
                    "documents": [doc.to_dict() for doc in documents],
                    "limit": limit,
                    "offset": offset,
                }

        except Exception as e:
            logger.error(f"获取文档列表失败: {e}")
            raise ExceptionFactory.database_error(f"获取文档列表失败: {e}") from e

    @classmethod
    def get_document(cls, doc_id: int) -> Dict[str, Any]:
        """获取文档详情"""
        try:
            with DatabaseFactory.session_scope() as session:
                from ..models import Document

                document = session.query(Document).filter(Document.id == doc_id).first()
                if not document:
                    raise ExceptionFactory.not_found(f"文档不存在: {doc_id}")

                return document.to_dict()

        except Exception as e:
            if isinstance(e, Exception):
                raise
            logger.error(f"获取文档详情失败: {e}")
            raise ExceptionFactory.database_error(f"获取文档详情失败: {e}") from e

    # ============================================================
    # 标签管理
    # ============================================================

    @classmethod
    def add_tags(cls, doc_id: int, tags: List[str]) -> bool:
        """添加标签"""
        try:
            cls._ensure_metadata_columns()
            cls._update_metadata(doc_id, DocumentMetadata(tags=tags))
            return True
        except Exception as e:
            logger.error(f"添加标签失败: {e}")
            return False

    @classmethod
    def get_all_tags(cls) -> List[Dict[str, Any]]:
        """获取所有标签"""
        try:
            with DatabaseFactory.session_scope():
                # 这里简化实现，实际应该有专门的标签表
                return []
        except Exception as e:
            logger.error(f"获取标签失败: {e}")
            return []

    # ============================================================
    # 统计信息
    # ============================================================

    @classmethod
    def get_statistics(cls) -> Dict[str, Any]:
        """获取统计信息"""
        try:
            cls._ensure_metadata_columns()

            with DatabaseFactory.session_scope() as session:
                from sqlalchemy import func

                from ..models import Document

                # 总文档数
                total = session.query(func.count(Document.id)).scalar()

                # 按状态统计
                status_counts = {}
                for status in DocumentStatus:
                    count = (
                        session.query(func.count(Document.id))
                        .filter(Document.status == status.value)
                        .scalar()
                    )
                    status_counts[status.value] = count

                # 总大小
                total_size = session.query(func.sum(Document.file_size)).scalar() or 0

                # 总切块数
                total_chunks = session.query(func.sum(Document.chunk_count)).scalar() or 0

                return {
                    "total_documents": total,
                    "status_counts": status_counts,
                    "total_size_mb": round(total_size / (1024 * 1024), 2),
                    "total_chunks": total_chunks,
                }

        except Exception as e:
            logger.error(f"获取统计失败: {e}")
            raise ExceptionFactory.database_error(f"获取统计失败: {e}") from e

    # ============================================================
    # 内部方法
    # ============================================================

    @classmethod
    def _generate_file_id(cls) -> str:
        """生成文件ID"""
        import os

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        random_hex = os.urandom(4).hex()
        return f"{timestamp}_{random_hex}"

    @classmethod
    def _auto_detect_metadata(cls, filename: str, content: bytes) -> Dict[str, Any]:
        """自动识别元数据"""
        metadata = {}

        try:
            text = content.decode("utf-8", errors="ignore")[:2000]
        except Exception:
            text = filename

        # 文档类型
        type_keywords = {
            "training_plan": ["培养方案", "培养计划"],
            "student_handbook": ["学生手册", "手册"],
            "course_outline": ["课程大纲", "教学大纲"],
            "notice": ["通知", "公告"],
            "policy": ["政策", "规定"],
        }

        for doc_type, keywords in type_keywords.items():
            for keyword in keywords:
                if keyword in filename or keyword in text:
                    metadata["doc_type"] = doc_type
                    break

        # 学生层次
        level_keywords = {
            "undergraduate": ["本科", "本科生"],
            "graduate": ["研究生", "硕士"],
            "doctoral": ["博士"],
        }

        for level, keywords in level_keywords.items():
            for keyword in keywords:
                if keyword in filename or keyword in text:
                    metadata["student_level"] = level
                    break

        # 学院
        colleges = ["计算机学院", "水利学院", "电气工程学院"]
        for college in colleges:
            if college in filename or college in text:
                metadata["college"] = college
                break

        return metadata

    @classmethod
    def _save_to_database(cls, **kwargs) -> int:
        """保存到数据库"""
        metadata: DocumentMetadata | None = kwargs.pop("metadata", None)
        with DatabaseFactory.session_scope() as session:
            from ..models import Document

            document = Document(
                filename=kwargs["filename"],
                original_filename=kwargs["filename"],
                file_path=kwargs["file_path"],
                file_size=kwargs["file_size"],
                file_type=kwargs["file_type"],
                doc_type=metadata.doc_type if metadata else None,
                student_level=metadata.student_level if metadata else None,
                college=metadata.college if metadata else None,
                major=metadata.major if metadata else None,
                tags=",".join(metadata.tags) if metadata and metadata.tags else None,
                chunk_count=0,
                status=DocumentStatus.COMPLETED.value,
            )
            session.add(document)
            session.flush()
            return document.id

    @classmethod
    def _update_metadata(cls, doc_id: int, metadata: DocumentMetadata):
        """更新元数据（持久化到数据库）"""
        with DatabaseFactory.session_scope() as session:
            from ..models import Document

            document = session.query(Document).filter(Document.id == doc_id).first()
            if not document:
                raise ExceptionFactory.not_found(f"文档不存在: {doc_id}")

            # 仅覆盖显式提供的字段，保留未指定字段
            if metadata.doc_type and metadata.doc_type != "other":
                document.doc_type = metadata.doc_type
            if metadata.student_level and metadata.student_level != "all":
                document.student_level = metadata.student_level
            if metadata.college:
                document.college = metadata.college
            if metadata.major:
                document.major = metadata.major
            if metadata.tags:
                existing = set(document.tags.split(",")) if document.tags else set()
                merged = existing | set(metadata.tags)
                document.tags = ",".join(sorted(merged))

            document.updated_at = datetime.now()
            logger.info(f"更新元数据: doc_id={doc_id}")

    @classmethod
    def _create_version(cls, doc_id: int, file_path: Path, file_size: int, version: int = 1):
        """创建版本记录"""
        # 实际应该有版本表
        logger.info(f"创建版本: doc_id={doc_id}, version={version}")

    @classmethod
    def _get_latest_version(cls, doc_id: int) -> int:
        """获取最新版本号"""
        # 实际应该查询版本表
        return 1

    @classmethod
    def _index_document(cls, doc_id: int):
        """索引文档"""
        try:
            with DatabaseFactory.session_scope() as session:
                from ..models import Document

                document = session.query(Document).filter(Document.id == doc_id).first()
                if document:
                    document.status = DocumentStatus.COMPLETED.value
                    document.chunk_count = 10  # 模拟
                    logger.info(f"文档索引完成: {document.filename}")
        except Exception as e:
            logger.error(f"文档索引失败: {e}")

    # ============================================================
    # 配置接口
    # ============================================================

    @classmethod
    def get_doc_types(cls) -> List[Dict[str, str]]:
        """获取文档类型"""
        return [
            {"value": "training_plan", "label": "培养方案", "icon": "📋"},
            {"value": "student_handbook", "label": "学生手册", "icon": "📖"},
            {"value": "course_outline", "label": "课程大纲", "icon": "📚"},
            {"value": "notice", "label": "通知公告", "icon": "📢"},
            {"value": "policy", "label": "政策文件", "icon": "📜"},
            {"value": "faq", "label": "常见问题", "icon": "❓"},
            {"value": "other", "label": "其他", "icon": "📁"},
        ]

    @classmethod
    def get_student_levels(cls) -> List[Dict[str, str]]:
        """获取学生层次"""
        return [
            {"value": "undergraduate", "label": "本科生", "icon": "🎓"},
            {"value": "graduate", "label": "研究生", "icon": "👨‍🎓"},
            {"value": "doctoral", "label": "博士生", "icon": "👨‍🔬"},
            {"value": "all", "label": "通用", "icon": "👥"},
        ]

    @classmethod
    def get_colleges(cls) -> List[str]:
        """获取学院列表"""
        return [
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
            "信息工程学院",
        ]
