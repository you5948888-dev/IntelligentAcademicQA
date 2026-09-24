"""app/services/knowledge_base_service.py 企业级知识库服务确定性单测。"""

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
    monkeypatch.setattr(KnowledgeBaseService, "STORAGE_DIR", tmp_path / "kb")
    return KnowledgeBaseService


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

    def test_from_filename(self, svc):
        meta = svc._auto_detect_metadata("水利学院通知.pdf", b"")
        assert meta["doc_type"] == "notice"
        assert meta["college"] == "水利学院"

    def test_default(self, svc):
        meta = svc._auto_detect_metadata("通用.txt", b"")
        assert "doc_type" not in meta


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
    def test_generate_file_id_unique(self, svc):
        assert svc._generate_file_id() != svc._generate_file_id()

    def test_get_latest_version(self, svc):
        assert svc._get_latest_version(1) == 1

    def test_ensure_metadata_columns_idempotent(self, svc):
        svc._ensure_metadata_columns()
        svc._ensure_metadata_columns()  # 二次调用无副作用
