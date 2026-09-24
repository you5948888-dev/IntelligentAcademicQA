"""app/api/knowledge_base_api.py 知识库管理API确定性单测。

服务层用桩注入：不加载 BGE 模型、不触碰 Chroma 与真实数据库。
"""

import asyncio

import pytest
from fastapi import HTTPException

from app.api import knowledge_base_api
from app.services import knowledge_base_service


def run(coro):
    return asyncio.run(coro)


class FakeUploadFile:
    """UploadFile 桩，只实现接口用到的 filename 与 read。"""

    def __init__(self, filename, content=b"content"):
        self.filename = filename
        self._content = content

    async def read(self):
        return self._content


@pytest.fixture
def stub_upload(monkeypatch):
    """替换 KnowledgeBaseService.upload_document，记录调用参数。"""
    calls = {}

    def fake_upload(file_content, filename, metadata=None, auto_detect=True):
        calls.update(
            {
                "file_content": file_content,
                "filename": filename,
                "metadata": metadata,
                "auto_detect": auto_detect,
            }
        )
        return {"id": 1, "filename": filename, "status": "completed", "chunk_count": 8}

    monkeypatch.setattr(knowledge_base_service.KnowledgeBaseService, "upload_document", fake_upload)
    return calls


class TestUploadDocument:
    def test_success_builds_metadata(self, stub_upload):
        result = run(
            knowledge_base_api.upload_document(
                file=FakeUploadFile("培养方案.pdf"),
                doc_type="training_plan",
                student_level="undergraduate",
                college="计算机学院",
                major="软件工程",
                auto_detect=False,
            )
        )

        assert result["status"] == "success"
        assert result["data"]["chunk_count"] == 8
        assert stub_upload["filename"] == "培养方案.pdf"
        assert stub_upload["auto_detect"] is False
        metadata = stub_upload["metadata"]
        assert metadata.doc_type == "training_plan"
        assert metadata.student_level == "undergraduate"
        assert metadata.college == "计算机学院"
        assert metadata.major == "软件工程"

    def test_rejects_unsupported_extension(self, stub_upload):
        with pytest.raises(HTTPException) as exc_info:
            run(knowledge_base_api.upload_document(file=FakeUploadFile("病毒.exe")))
        assert exc_info.value.status_code == 400
        assert ".exe" in exc_info.value.detail
        assert stub_upload == {}

    def test_rejects_oversized_file(self, stub_upload, monkeypatch):
        monkeypatch.setattr(knowledge_base_api, "MAX_UPLOAD_SIZE_MB", 1)
        big = FakeUploadFile("大文件.txt", b"x" * (2 * 1024 * 1024))
        with pytest.raises(HTTPException) as exc_info:
            run(knowledge_base_api.upload_document(file=big))
        assert exc_info.value.status_code == 413
        assert stub_upload == {}

    def test_internal_error_propagates_without_leaking(self, stub_upload, monkeypatch):
        def boom(*args, **kwargs):
            raise RuntimeError("内部细节: /opt/secret/model 不存在")

        monkeypatch.setattr(knowledge_base_service.KnowledgeBaseService, "upload_document", boom)
        with pytest.raises(RuntimeError):
            run(knowledge_base_api.upload_document(file=FakeUploadFile("a.txt")))


class TestBatchImport:
    def test_merges_scan_and_index_result(self, monkeypatch):
        class FakeScanner:
            def scan_and_index(self):
                return {"success": 2, "failed": 0, "skipped": 5, "total_files": 7}

        monkeypatch.setattr(
            knowledge_base_service.KnowledgeBaseService,
            "reindex_all",
            lambda: {"indexed_files": 7, "chunk_count": 99},
        )
        from app.services import scanner_service

        monkeypatch.setattr(scanner_service, "get_scanner", lambda: FakeScanner())

        result = run(knowledge_base_api.batch_import())
        assert result["status"] == "success"
        assert result["data"] == {
            "success": 2,
            "failed": 0,
            "skipped": 5,
            "total_files": 7,
            "indexed_files": 7,
            "chunk_count": 99,
        }


class TestReindex:
    def test_returns_service_result(self, monkeypatch):
        payload = {"removed_chunks": 3, "total_files": 4, "chunk_count": 12}
        monkeypatch.setattr(
            knowledge_base_service.KnowledgeBaseService, "reindex_all", lambda: payload
        )
        result = run(knowledge_base_api.reindex())
        assert result == {"status": "success", "data": payload}


class TestDocuments:
    def test_list_documents(self, monkeypatch):
        payload = {"total": 1, "documents": [{"id": 1}], "limit": 50, "offset": 0}
        monkeypatch.setattr(
            knowledge_base_service.KnowledgeBaseService, "get_documents", lambda **kwargs: payload
        )
        result = run(knowledge_base_api.get_documents(college="计算机学院", limit=10))
        assert result["data"] == payload

    def test_get_document(self, monkeypatch):
        monkeypatch.setattr(
            knowledge_base_service.KnowledgeBaseService,
            "get_document",
            lambda doc_id: {"id": doc_id, "filename": "a.txt"},
        )
        result = run(knowledge_base_api.get_document(7))
        assert result["data"]["id"] == 7

    def test_delete_document(self, monkeypatch):
        deleted = []
        monkeypatch.setattr(
            knowledge_base_service.KnowledgeBaseService,
            "delete_document",
            lambda doc_id: deleted.append(doc_id) or True,
        )
        result = run(knowledge_base_api.delete_document(3))
        assert result["status"] == "success"
        assert deleted == [3]


class TestMetadataEndpoints:
    def test_statistics(self, monkeypatch):
        monkeypatch.setattr(
            knowledge_base_service.KnowledgeBaseService,
            "get_statistics",
            lambda: {"total_documents": 2},
        )
        assert run(knowledge_base_api.get_statistics())["data"] == {"total_documents": 2}

    def test_config_lists(self):
        assert run(knowledge_base_api.get_doc_types())["data"]
        assert run(knowledge_base_api.get_student_levels())["data"]
        assert "计算机学院" in run(knowledge_base_api.get_colleges())["data"]
