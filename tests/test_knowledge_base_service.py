"""app/services/knowledge_base_service.py 企业级知识库服务确定性单测。"""

from pathlib import Path

import pytest

from app.core.database import DatabaseFactory
from app.core.exceptions import NotFoundException
from app.services.knowledge_base_service import (
    DocumentMetadata,
    DocumentStatus,
    KnowledgeBaseService,
)


@pytest.fixture
def db(monkeypatch):
    """初始化 sqlite 内存库并建表，测试后重置。"""
    monkeypatch.setattr(DatabaseFactory, "_engine", None)
    monkeypatch.setattr(DatabaseFactory, "_session_factory", None)
    monkeypatch.setattr(DatabaseFactory, "_initialized", False)
    DatabaseFactory.initialize("sqlite:///:memory:")
    DatabaseFactory.create_tables()
    yield
    DatabaseFactory.close()
    monkeypatch.setattr(DatabaseFactory, "_engine", None)
    monkeypatch.setattr(DatabaseFactory, "_session_factory", None)
    monkeypatch.setattr(DatabaseFactory, "_initialized", False)


@pytest.fixture
def svc(db, tmp_path, monkeypatch):
    """知识库服务：落盘目录改到临时目录，向量库读写全部用桩，避免加载 BGE 模型。"""
    monkeypatch.setattr(KnowledgeBaseService, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(KnowledgeBaseService, "_ingest_file", lambda file_path, extra_metadata: 10)
    monkeypatch.setattr(KnowledgeBaseService, "_remove_from_vectorstore", lambda source_file: 1)
    return KnowledgeBaseService


@pytest.fixture
def svc_upload_dir(svc, tmp_path):
    return tmp_path / "uploads"


class TestUploadDocument:
    def test_auto_detect(self, svc):
        result = svc.upload_document(
            "本科计算机学院培养方案内容".encode(),
            "本科计算机学院培养方案.txt",
        )
        assert result["doc_type"] == "training_plan"
        assert result["student_level"] == "undergraduate"
        assert result["college"] == "计算机学院"
        assert result["status"] == "completed"
        assert result["version"] == 1

    def test_explicit_metadata(self, svc):
        meta = DocumentMetadata(
            doc_type="faq",
            student_level="doctoral",
            college="法学院",
            major="软件工程",
            tags=["新生"],
        )
        result = svc.upload_document(b"content", "任意.txt", metadata=meta)
        assert result["doc_type"] == "faq"
        assert result["student_level"] == "doctoral"
        assert result["college"] == "法学院"
        assert result["major"] == "软件工程"
        assert result["tags"] == ["新生"]

    def test_auto_detect_off(self, svc):
        meta = DocumentMetadata(doc_type="other", student_level="all")
        result = svc.upload_document(b"x", "培养方案.txt", metadata=meta, auto_detect=False)
        assert result["doc_type"] == "other"

    def test_persisted_in_db(self, svc):
        svc.upload_document(b"body", "通知公告.txt")
        listing = svc.get_documents()
        assert listing["total"] == 1
        assert listing["documents"][0]["status"] == DocumentStatus.COMPLETED.value
        assert listing["documents"][0]["chunk_count"] == 10
        # 元数据已持久化
        assert listing["documents"][0]["doc_type"] == "notice"


class TestGetDocuments:
    def test_filters_and_pagination(self, svc):
        svc.upload_document(b"a", "本科培养方案.txt")
        svc.upload_document(b"b", "研究生手册.txt")
        svc.upload_document(b"c", "通知.txt")

        assert svc.get_documents(doc_type="training_plan")["total"] == 1
        assert svc.get_documents(student_level="graduate")["total"] == 1
        assert svc.get_documents(search="培养")["total"] == 1
        assert svc.get_documents(limit=2, offset=0)["total"] == 3
        assert len(svc.get_documents(limit=2)["documents"]) == 2

    def test_sort_by_id(self, svc):
        svc.upload_document(b"a", "a.txt")
        svc.upload_document(b"b", "b.txt")
        asc = svc.get_documents(sort_by="id", sort_order="asc")["documents"]
        desc = svc.get_documents(sort_by="id", sort_order="desc")["documents"]
        assert [d["id"] for d in asc] == sorted(d["id"] for d in asc)
        assert desc[0]["id"] > asc[0]["id"]

    def test_excludes_archived_by_default(self, svc):
        uploaded = svc.upload_document(b"x", "待归档.txt")
        svc.delete_document(uploaded["id"], soft_delete=True)
        assert svc.get_documents()["total"] == 0
        assert svc.get_documents(status=DocumentStatus.ARCHIVED.value)["total"] == 1


class TestGetDocument:
    def test_found(self, svc):
        uploaded = svc.upload_document(b"x", "a.txt")
        detail = svc.get_document(uploaded["id"])
        assert detail["filename"] == "a.txt"

    def test_not_found(self, svc):
        with pytest.raises(NotFoundException):
            svc.get_document(9999)


class TestUpdateDocument:
    def test_metadata_only(self, svc):
        uploaded = svc.upload_document(b"x", "a.txt")
        updated = svc.update_document(uploaded["id"], metadata=DocumentMetadata(doc_type="policy"))
        assert updated["id"] == uploaded["id"]

    def test_with_new_file_creates_version(self, svc):
        uploaded = svc.upload_document(b"old", "a.txt")
        updated = svc.update_document(uploaded["id"], file_content=b"new", filename="b.txt")
        assert updated["filename"] == "b.txt"
        assert updated["file_size"] == 3
        assert updated["file_path"] != uploaded["file_path"]

    def test_not_found(self, svc):
        with pytest.raises(NotFoundException):
            svc.update_document(9999, metadata=DocumentMetadata())


class TestDeleteDocument:
    def test_soft_delete(self, svc):
        uploaded = svc.upload_document(b"x", "a.txt")
        assert svc.delete_document(uploaded["id"]) is True
        listing = svc.get_documents(status=DocumentStatus.ARCHIVED.value)
        assert listing["documents"][0]["status"] == DocumentStatus.ARCHIVED.value

    def test_hard_delete(self, svc):
        uploaded = svc.upload_document(b"x", "a.txt")
        assert svc.delete_document(uploaded["id"], soft_delete=False) is True
        assert svc.get_documents()["total"] == 0

    def test_not_found(self, svc):
        with pytest.raises(NotFoundException):
            svc.delete_document(9999)


class TestTags:
    def test_add_tags(self, svc):
        uploaded = svc.upload_document(b"x", "a.txt")
        assert svc.add_tags(uploaded["id"], ["重要", "新政策"]) is True

    def test_get_all_tags_empty(self, svc):
        assert svc.get_all_tags() == []


class TestStatistics:
    def test_counts(self, svc):
        svc.upload_document(b"a", "培养方案.txt")
        svc.upload_document(b"bb", "学生手册.txt")
        stats = svc.get_statistics()
        assert stats["total_documents"] == 2
        assert stats["status_counts"]["completed"] == 2
        assert stats["total_size_mb"] == round(3 / (1024 * 1024), 2)
        assert stats["total_chunks"] == 20


class TestAutoDetectMetadata:
    def test_from_content(self, svc):
        meta = svc._auto_detect_metadata("任意.txt", "研究生培养方案".encode())
        assert meta["doc_type"] == "training_plan"
        assert meta["student_level"] == "graduate"

    def test_major_from_training_plan_filename(self, svc):
        meta = svc._auto_detect_metadata("人工智能专业培养方案.pdf", b"")
        assert meta["doc_type"] == "training_plan"
        assert meta["major"] == "人工智能"

    def test_major_not_guessed_for_other_documents(self, svc):
        meta = svc._auto_detect_metadata("学生手册.pdf", b"")
        assert meta["major"] is None

    def test_from_filename(self, svc):
        meta = svc._auto_detect_metadata("水利学院通知.pdf", b"")
        assert meta["doc_type"] == "notice"
        assert meta["college"] == "水利学院"

    def test_default(self, svc):
        meta = svc._auto_detect_metadata("通用.txt", b"")
        assert meta == {
            "doc_type": "other",
            "student_level": "all",
            "college": None,
            "major": None,
        }


class TestConfigLists:
    def test_get_doc_types(self, svc):
        types = svc.get_doc_types()
        assert len(types) == 7
        assert types[0]["value"] == "training_plan"

    def test_get_student_levels(self, svc):
        levels = svc.get_student_levels()
        assert len(levels) == 4

    def test_get_colleges(self, svc):
        colleges = svc.get_colleges()
        assert "计算机学院" in colleges


class TestInternals:
    def test_get_latest_version(self, svc):
        assert svc._get_latest_version(1) == 1

    def test_ensure_metadata_columns_idempotent(self, svc):
        svc._ensure_metadata_columns()
        svc._ensure_metadata_columns()  # 二次调用无副作用


class TestUploadStorage:
    def test_file_written_to_knowledge_base_uploads(self, svc, svc_upload_dir):
        result = svc.upload_document("正文内容".encode(), "培养方案.txt")
        stored = Path(result["file_path"])
        assert stored.parent == svc_upload_dir
        assert stored.name == "培养方案.txt"
        assert stored.read_bytes() == "正文内容".encode()

    def test_duplicate_name_gets_suffix(self, svc, svc_upload_dir):
        first = svc.upload_document(b"a", "手册.txt")
        second = svc.upload_document(b"b", "手册.txt")
        assert Path(first["file_path"]).name == "手册.txt"
        assert Path(second["file_path"]).name == "手册_1.txt"

    def test_document_path_isolated_from_directory(self, svc, svc_upload_dir):
        result = svc.upload_document(b"x", "..\\..\\evil.txt")
        assert Path(result["file_path"]).parent == svc_upload_dir


class TestIndexDocument:
    def test_success_sets_completed_and_chunk_count(self, svc):
        result = svc.upload_document("正文".encode(), "a.txt")
        assert result["status"] == DocumentStatus.COMPLETED.value
        assert result["chunk_count"] == 10
        assert result["error_message"] is None

    def test_failure_keeps_generic_message(self, svc, monkeypatch):
        def boom(file_path, extra_metadata):
            raise RuntimeError("内部错误: 模型路径 /opt/secret 不存在")

        monkeypatch.setattr(KnowledgeBaseService, "_ingest_file", boom)
        result = svc.upload_document("正文".encode(), "a.txt")
        assert result["status"] == DocumentStatus.FAILED.value
        assert result["chunk_count"] == 0
        # 内部异常细节不落库、不外传
        assert "secret" not in (result["error_message"] or "")
        assert svc.get_document(result["id"])["error_message"] == result["error_message"]

    def test_empty_chunks_marks_failed(self, svc, monkeypatch):
        monkeypatch.setattr(KnowledgeBaseService, "_ingest_file", lambda file_path, meta: 0)
        result = svc.upload_document("正文".encode(), "a.txt")
        assert result["status"] == DocumentStatus.FAILED.value
        assert result["error_message"] == "未解析到有效文本内容"

    def test_reindex_removes_stale_chunks_before_ingest(self, svc, monkeypatch):
        removed = []
        monkeypatch.setattr(
            KnowledgeBaseService,
            "_remove_from_vectorstore",
            lambda source_file: removed.append(source_file) or 0,
        )
        result = svc.upload_document("正文".encode(), "a.txt")
        assert removed == [Path(result["file_path"]).name]


class TestDeleteCleansVectors:
    def test_soft_delete_removes_vectors(self, svc, monkeypatch):
        removed = []
        monkeypatch.setattr(
            KnowledgeBaseService,
            "_remove_from_vectorstore",
            lambda source_file: removed.append(source_file) or 1,
        )
        uploaded = svc.upload_document(b"x", "a.txt")
        removed.clear()
        svc.delete_document(uploaded["id"])
        assert removed == ["a.txt"]

    def test_hard_delete_removes_file_and_vectors(self, svc, monkeypatch):
        removed = []
        monkeypatch.setattr(
            KnowledgeBaseService,
            "_remove_from_vectorstore",
            lambda source_file: removed.append(source_file) or 1,
        )
        uploaded = svc.upload_document(b"x", "a.txt")
        removed.clear()
        svc.delete_document(uploaded["id"], soft_delete=False)
        assert removed == ["a.txt"]
        assert not Path(uploaded["file_path"]).exists()


class TestUpdateReindex:
    def test_new_file_reindexes_and_clears_old_vectors(self, svc, monkeypatch):
        calls = []
        monkeypatch.setattr(
            KnowledgeBaseService,
            "_index_document",
            classmethod(
                lambda cls, doc_id: calls.append(("index", doc_id)) or ("completed", 0, None)
            ),
        )
        monkeypatch.setattr(
            KnowledgeBaseService,
            "_remove_from_vectorstore",
            lambda source_file: calls.append(("remove", source_file)) or 1,
        )

        uploaded = svc.upload_document(b"old", "a.txt")
        calls.clear()

        updated = svc.update_document(uploaded["id"], file_content=b"new", filename="b.txt")

        assert updated["filename"] == "b.txt"
        assert updated["file_size"] == 3
        assert Path(updated["file_path"]).name == "b.txt"
        assert calls == [("remove", "a.txt"), ("index", uploaded["id"])]

    def test_metadata_only_does_not_reindex(self, svc, monkeypatch):
        calls = []
        monkeypatch.setattr(
            KnowledgeBaseService,
            "_index_document",
            classmethod(lambda cls, doc_id: calls.append(doc_id) or ("completed", 0, None)),
        )
        uploaded = svc.upload_document(b"x", "a.txt")
        calls.clear()

        svc.update_document(uploaded["id"], metadata=DocumentMetadata(doc_type="policy"))
        assert calls == []


class TestReindexAll:
    """reindex_all 用假的 rag.indexing 模块注入，完全不触碰 Chroma / BGE。"""

    def _fake_indexing(self, tmp_path, monkeypatch, counts, files=None):
        import sys
        import types

        kb = tmp_path / "knowledge_base"
        kb.mkdir(exist_ok=True)
        created = []
        for name in ["a.txt", "b.txt"] if files is None else files:
            target = kb / name
            target.write_text("正文", encoding="utf-8")
            created.append(target)

        fake = types.ModuleType("rag.indexing")
        fake.KNOWLEDGE_BASE_DIR = kb
        fake.SUPPORTED_EXTENSIONS = {".txt", ".pdf"}
        fake.clear_vectorstore = lambda: 7
        fake.count_chunks_by_source = lambda: counts
        fake.ingest_uploaded_files = lambda file_list, extra_metadata=None: {
            "document_count": 5,
            "uploaded_files": [p.name for p in file_list],
        }
        monkeypatch.setitem(sys.modules, "rag.indexing", fake)
        return created

    def test_backfills_chunk_counts(self, svc, tmp_path, monkeypatch):
        uploaded = svc.upload_document("正文".encode(), "a.txt")
        self._fake_indexing(tmp_path, monkeypatch, counts={Path(uploaded["file_path"]).name: 4})

        result = svc.reindex_all()
        assert result["removed_chunks"] == 7
        assert result["chunk_count"] == 5
        assert result["indexed_sources"] == 1
        assert svc.get_document(uploaded["id"])["chunk_count"] == 4
        assert svc.get_document(uploaded["id"])["status"] == DocumentStatus.COMPLETED.value

    def test_empty_knowledge_base_skips_ingest(self, svc, tmp_path, monkeypatch):
        monkeypatch.setattr(KnowledgeBaseService, "UPLOAD_DIR", tmp_path / "uploads")
        self._fake_indexing(tmp_path, monkeypatch, counts={}, files=[])

        result = svc.reindex_all()
        assert result["total_files"] == 0
        assert result["indexed_files"] == 0
        assert result["chunk_count"] == 0
