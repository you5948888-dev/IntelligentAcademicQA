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

    # 上传文件落盘目录，必须与 indexing.UPLOAD_DIR 指向同一位置：
    # 只有位于知识库目录内，/reindex 全量重建向量库时才会把上传文件一起索引进来。
    UPLOAD_DIR = Path("knowledge_base/uploads")

    @classmethod
    def init_storage(cls):
        """初始化存储"""
        cls.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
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

            # 2. 落盘到知识库上传目录（与 indexing.UPLOAD_DIR 一致），
            #    这样 /reindex 全量重建向量库时上传的文件不会被漏掉。
            file_ext = Path(filename).suffix.lower()
            file_path = cls._store_upload(filename, file_content)

            # 3. 保存到数据库（索引成功前状态保持 pending，不再直接谎报 completed）
            doc_id = cls._save_to_database(
                filename=filename,
                file_path=str(file_path),
                file_size=len(file_content),
                file_type=file_ext,
                metadata=metadata,
            )

            # 4. 创建初始版本
            cls._create_version(doc_id, file_path, len(file_content))

            # 5. 建立向量索引（解析 + 切块 + embedding），失败只标记状态，不阻断上传
            status, chunk_count, error_message = cls._index_document(doc_id)

            logger.info(f"文档上传成功: {filename} (status={status}, chunks={chunk_count})")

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
                "status": status,
                "chunk_count": chunk_count,
                "error_message": error_message,
            }

        except Exception as e:
            # 内部细节只进日志，返回给前端的是通用业务文案
            logger.exception(f"文档上传失败: {e}")
            raise ExceptionFactory.database_error(
                "文档上传失败，请检查文件格式或查看服务端日志"
            ) from e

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

            old_source_file = ""
            new_source_file = ""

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
                    old_source_file = Path(document.file_path).name

                    file_path = cls._store_upload(filename or document.filename, file_content)
                    new_source_file = file_path.name

                    # 更新数据库
                    document.file_path = str(file_path)
                    document.file_size = len(file_content)
                    document.file_type = file_path.suffix.lower()
                    if filename:
                        document.filename = filename

                    # 创建新版本
                    version = cls._get_latest_version(doc_id) + 1
                    cls._create_version(doc_id, file_path, len(file_content), version)

                    document.updated_at = datetime.now()

            if file_content:
                # 换文件后必须先清掉旧文件的向量，否则旧内容仍会被检索命中
                if old_source_file and old_source_file != new_source_file:
                    cls._remove_from_vectorstore(old_source_file)
                cls._index_document(doc_id)

            return cls.get_document(doc_id)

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
            source_file = ""

            with DatabaseFactory.session_scope() as session:
                from ..models import Document

                document = session.query(Document).filter(Document.id == doc_id).first()
                if not document:
                    raise ExceptionFactory.not_found(f"文档不存在: {doc_id}")

                source_file = Path(document.file_path).name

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

            # 数据库提交成功后再清理向量：归档/删除的文档不应再出现在检索结果里
            cls._remove_from_vectorstore(source_file)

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
                status=DocumentStatus.PENDING.value,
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
    def _index_document(cls, doc_id: int) -> tuple[str, int, str | None]:
        """把文档真正写进向量库，并回填真实切块数与状态。

        返回 (status, chunk_count, error_message)。索引失败不抛异常：文件已经落盘，
        调用方（上传接口）不应该因为 embedding 不可用就整单失败，可通过 /reindex 重试。
        """
        with DatabaseFactory.session_scope() as session:
            from ..models import Document

            document = session.query(Document).filter(Document.id == doc_id).first()
            if not document:
                return DocumentStatus.FAILED.value, 0, f"文档不存在: {doc_id}"

            file_path = Path(document.file_path)
            extra_metadata = {
                "college": document.college,
                "major": document.major,
                "doc_type": document.doc_type,
                "student_level": document.student_level,
                "source_file": file_path.name,
            }

        chunk_count = 0
        status = DocumentStatus.COMPLETED.value
        error_message: str | None = None

        try:
            # 同一来源重复索引前先清掉旧切块，避免向量库出现重复内容
            cls._remove_from_vectorstore(file_path.name)
            chunk_count = cls._ingest_file(file_path, extra_metadata)
            if chunk_count <= 0:
                status = DocumentStatus.FAILED.value
                error_message = "未解析到有效文本内容"
        except Exception as exc:
            status = DocumentStatus.FAILED.value
            # 内部异常细节只进日志，落库/返回给前端的是通用文案
            error_message = "文档解析或向量化失败，请检查文件格式或查看服务端日志"
            logger.warning(f"文档索引失败: doc_id={doc_id}, file={file_path.name}, error={exc}")

        with DatabaseFactory.session_scope() as session:
            from ..models import Document

            document = session.query(Document).filter(Document.id == doc_id).first()
            if document:
                document.status = status
                document.chunk_count = chunk_count
                document.error_message = error_message
                document.updated_at = datetime.now()

        if status == DocumentStatus.COMPLETED.value:
            logger.info(f"文档索引完成: {file_path.name} ({chunk_count} 个切块)")
        return status, chunk_count, error_message

    @classmethod
    def _store_upload(cls, filename: str, file_content: bytes) -> Path:
        """把上传内容落盘到知识库上传目录，重名时自动追加序号。"""
        cls.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

        safe_name = Path(filename).name
        target = cls.UPLOAD_DIR / safe_name
        index = 1
        while target.exists():
            target = cls.UPLOAD_DIR / f"{Path(safe_name).stem}_{index}{Path(safe_name).suffix}"
            index += 1

        target.write_bytes(file_content)
        return target

    @classmethod
    def _ingest_file(cls, file_path: Path, extra_metadata: Dict[str, Any]) -> int:
        """调用底层索引器把文件写入向量库，返回切块数。

        刻意保留成独立方法：真实 embedding 依赖本地 BGE 模型，单测通过替换本方法
        保持确定性，不引入模型和 Chroma 依赖。
        """
        from indexing import ingest_uploaded_files

        stats = ingest_uploaded_files([file_path], extra_metadata=extra_metadata)
        return int(stats.get("document_count") or 0)

    @classmethod
    def _remove_from_vectorstore(cls, source_file: str) -> int:
        """按来源文件名清理向量切块；向量库不可用时只记日志，不阻断文档管理。"""
        if not source_file:
            return 0
        try:
            from indexing import remove_documents_by_source

            removed = remove_documents_by_source(source_file)
        except Exception as exc:
            logger.warning(f"清理向量失败: source_file={source_file}, error={exc}")
            return 0

        if removed:
            logger.info(f"已清理向量切块: {source_file} ({removed} 条)")
        return removed

    @classmethod
    def _clear_vectorstore(cls) -> int:
        """清空向量库全部切块，返回清理条数。"""
        try:
            from indexing import clear_vectorstore

            return clear_vectorstore()
        except Exception as exc:
            logger.warning(f"清空向量库失败: {exc}")
            return 0

    @classmethod
    def _backfill_chunk_counts(cls) -> Dict[str, int]:
        """用向量库的真实切块数回填文档表，替换掉历史遗留的估算值。"""
        try:
            from indexing import count_chunks_by_source

            counts = count_chunks_by_source()
        except Exception as exc:
            logger.warning(f"统计向量切块失败: {exc}")
            counts = {}

        with DatabaseFactory.session_scope() as session:
            from ..models import Document

            documents = session.query(Document).all()
            for document in documents:
                chunk_count = counts.get(Path(document.file_path).name, 0)
                document.chunk_count = chunk_count
                if chunk_count and document.status != DocumentStatus.ARCHIVED.value:
                    document.status = DocumentStatus.COMPLETED.value
                    document.error_message = None
            total = len(documents)

        return {"documents": total, "indexed_sources": len(counts)}

    @classmethod
    def reindex_all(cls) -> Dict[str, Any]:
        """清空并重建整个知识库的向量索引，随后回填文档表。

        上传文件（knowledge_base/uploads）在目录里看不出用户选择过的学院/专业，
        因此按文档表登记的信息逐个覆盖元数据；每次重建还顺带清掉已删除文档的残留向量。
        """
        from indexing import KNOWLEDGE_BASE_DIR, SUPPORTED_EXTENSIONS

        files = [
            path
            for path in sorted(Path(KNOWLEDGE_BASE_DIR).rglob("*"))
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        ]

        metadata_by_source = {}
        with DatabaseFactory.session_scope() as session:
            from ..models import Document

            for document in session.query(Document).all():
                if document.status == DocumentStatus.ARCHIVED.value:
                    continue
                metadata_by_source[Path(document.file_path).name] = {
                    "college": document.college,
                    "major": document.major,
                    "doc_type": document.doc_type,
                    "student_level": document.student_level,
                }

        def resolve_metadata(path: Path) -> Dict[str, Any] | None:
            metadata = dict(metadata_by_source.get(path.name) or {})
            metadata["source_file"] = path.name
            return metadata

        removed = cls._clear_vectorstore()

        result: Dict[str, Any] = {
            "removed_chunks": removed,
            "total_files": len(files),
            "indexed_files": 0,
            "chunk_count": 0,
            "failed_files": [],
        }

        if not files:
            result.update(cls._backfill_chunk_counts())
            return result

        try:
            from indexing import ingest_uploaded_files

            stats = ingest_uploaded_files(files, extra_metadata=resolve_metadata)
            result["indexed_files"] = len(stats.get("uploaded_files") or [])
            result["chunk_count"] = int(stats.get("document_count") or 0)
            result["failed_files"] = stats.get("failed_files") or []
        except Exception as exc:
            logger.warning(f"重建向量索引失败: {exc}")
            raise ExceptionFactory.database_error("向量索引重建失败，请查看服务端日志") from exc

        result.update(cls._backfill_chunk_counts())
        logger.info(f"知识库索引重建完成: {result}")
        return result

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
