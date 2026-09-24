"""app/services/knowledge_service.py 知识库管理服务确定性单测。"""

from types import SimpleNamespace

import pytest

from app.services import knowledge_service
from app.services.knowledge_service import KnowledgeBaseService


@pytest.fixture
def svc(tmp_path):
    return KnowledgeBaseService(base_dir=str(tmp_path / "kb"))


class TestUploadDocument:
    def test_auto_detect_metadata(self, svc):
        result = svc.upload_document(
            "本科计算机学院培养方案正文内容".encode(),
            "本科计算机学院培养方案.txt",
        )
        assert result["doc_type"] == "training_plan"
        assert result["student_level"] == "undergraduate"
        assert result["college"] == "计算机学院"
        assert result["status"] == "completed"

        doc = svc.get_document(result["id"])
        assert doc["filename"] == "本科计算机学院培养方案.txt"
        assert doc["chunk_count"] == 10

    def test_explicit_metadata_override(self, svc):
        result = svc.upload_document(
            b"content",
            "任意文件.txt",
            doc_type="faq",
            student_level="doctoral",
            college="法学院",
            major="人工智能",
        )
        assert result["doc_type"] == "faq"
        assert result["student_level"] == "doctoral"
        assert result["college"] == "法学院"
        assert result["major"] == "人工智能"

    def test_pdf_no_preview_but_name_detected(self, svc):
        result = svc.upload_document(b"%PDF-1.4 x", "研究生培养方案.pdf")
        assert result["doc_type"] == "training_plan"
        assert result["student_level"] == "graduate"

    def test_file_written_to_disk(self, svc):
        result = svc.upload_document(b"hello", "通用.txt")
        from pathlib import Path

        assert Path(result["save_path"]).exists()
        assert Path(result["save_path"]).read_bytes() == b"hello"

    def test_default_detection(self, svc):
        result = svc.upload_document(b"x", "随机命名文件.md")
        assert result["doc_type"] == "other"
        assert result["student_level"] == "all"


class TestListDocuments:
    def test_filter_and_pagination(self, svc):
        svc.upload_document(b"a", "本科培养方案.txt")
        svc.upload_document(b"b", "研究生手册.txt")
        svc.upload_document(b"c", "通知公告.txt")

        training = svc.list_documents(doc_type="training_plan")
        assert len(training) == 1

        undergrad = svc.list_documents(student_level="undergraduate")
        assert len(undergrad) == 1

        college_filter = svc.list_documents(college="计算机学院")
        assert len(college_filter) == 0

        page = svc.list_documents(limit=2, offset=0)
        assert len(page) == 2


class TestGetDocument:
    def test_found(self, svc):
        uploaded = svc.upload_document(b"x", "a.txt")
        detail = svc.get_document(uploaded["id"])
        assert detail["id"] == uploaded["id"]

    def test_not_found(self, svc):
        assert svc.get_document("nope") is None


class TestDeleteDocument:
    def test_delete_file_and_record(self, svc):
        uploaded = svc.upload_document(b"x", "delete-me.txt")
        assert svc.delete_document(uploaded["id"]) is True
        assert svc.get_document(uploaded["id"]) is None

    def test_delete_missing(self, svc):
        assert svc.delete_document("nope") is False


class TestReindexDocument:
    def test_reindex(self, svc):
        uploaded = svc.upload_document(b"x", "a.txt")
        assert svc.reindex_document(uploaded["id"]) is True
        doc = svc.get_document(uploaded["id"])
        assert doc["status"] == "completed"

    def test_reindex_missing(self, svc):
        assert svc.reindex_document("nope") is False


class TestStatistics:
    def test_counts(self, svc):
        svc.upload_document(b"a", "本科培养方案.txt")
        svc.upload_document(b"b", "研究生培养方案.txt")
        svc.upload_document(b"c", "通知.txt")

        stats = svc.get_statistics()
        assert stats["total_documents"] == 3
        assert stats["by_type"]["training_plan"] == 2
        assert stats["by_type"]["notice"] == 1
        assert stats["by_level"]["undergraduate"] == 1
        assert stats["by_level"]["graduate"] == 1
        assert stats["total_chunks"] == 30
        assert stats["by_status"]["completed"] == 3


class TestDetection:
    def test_detect_doc_type(self, svc):
        assert svc._detect_doc_type("学生手册.pdf", "") == "student_handbook"
        assert svc._detect_doc_type("普通文件.pdf", "") == "other"

    def test_detect_student_level(self, svc):
        assert svc._detect_student_level("博士生管理规定.txt", "") == "doctoral"
        assert svc._detect_student_level("通用.txt", "") == "all"

    def test_detect_college(self, svc):
        assert svc._detect_college("水利学院通知.txt", "") == "水利学院"
        assert svc._detect_college("普通.txt", "") is None

    def test_detect_major(self, svc):
        assert svc._detect_major("人工智能课程大纲.txt", "") == "人工智能"
        assert svc._detect_major("普通.txt", "") is None


class TestConvenienceFunctions:
    def test_upload_and_statistics(self, monkeypatch, tmp_path):
        stub = SimpleNamespace(
            upload_document=lambda content, filename, **kw: {"id": "x", "status": "completed"},
            list_documents=lambda **kw: [],
            get_document=lambda fid: None,
            delete_document=lambda fid: False,
            get_statistics=lambda: {"total_documents": 0},
        )
        monkeypatch.setattr(knowledge_service, "knowledge_base_service", stub)
        assert knowledge_service.upload_document(b"x", "a.txt")["id"] == "x"
        assert knowledge_service.list_documents() == []
        assert knowledge_service.get_document("1") is None
        assert knowledge_service.delete_document("1") is False
        assert knowledge_service.get_statistics()["total_documents"] == 0
