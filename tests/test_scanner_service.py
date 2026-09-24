"""app/services/scanner_service.py 知识库扫描服务确定性单测。"""

import json
from pathlib import Path

import pytest

from app.core.database import DatabaseFactory
from app.models import Document
from app.services.scanner_service import (
    KnowledgeBaseScanner,
    get_scanner,
    scan_knowledge_base,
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
def state_path(tmp_path, monkeypatch):
    """将扫描状态文件指向临时目录。"""
    path = tmp_path / ".scan_state.json"
    monkeypatch.setattr(KnowledgeBaseScanner, "STATE_FILE", str(path))
    return path


class TestLoadState:
    def test_default_when_missing(self, state_path):
        scanner = KnowledgeBaseScanner(scan_dir=str(tmp_path_for(state_path)))
        assert scanner.state == {"last_scan": None, "files": []}

    def test_load_existing(self, state_path):
        state_path.write_text(json.dumps({"last_scan": "2026-01-01", "files": {"a": "b"}}))
        scanner = KnowledgeBaseScanner(scan_dir=".")
        assert scanner.state == {"last_scan": "2026-01-01", "files": {"a": "b"}}


def tmp_path_for(state_path):
    return state_path.parent


class TestSaveState:
    def test_save_writes_json(self, state_path):
        scanner = KnowledgeBaseScanner(scan_dir=".")
        files = [{"hash": "h1", "path": "a.txt"}]
        scanner._save_state(files)
        saved = json.loads(state_path.read_text())
        assert saved["files"] == ["a.txt"]
        assert "last_scan" in saved


class TestScanFiles:
    def test_scans_supported_files_only(self, tmp_path):
        scan_dir = tmp_path / "kb"
        scan_dir.mkdir()
        (scan_dir / "培养方案.txt").write_text("内容")
        (scan_dir / "notes.md").write_text("# 标题")
        (scan_dir / "photo.pdf").write_bytes(b"%PDF-1.4")
        (scan_dir / "skip.exe").write_bytes(b"MZ")
        (scan_dir / ".hidden.txt").write_text("x")
        (scan_dir / "_internal.txt").write_text("x")

        scanner = KnowledgeBaseScanner(scan_dir=str(scan_dir))
        files = scanner._scan_files()
        names = {f["name"] for f in files}
        assert names == {"培养方案.txt", "notes.md", "photo.pdf"}
        assert all(f["hash"] for f in files)
        assert all(f["metadata"]["doc_type"] for f in files)

    def test_missing_dir_returns_empty(self, tmp_path):
        scanner = KnowledgeBaseScanner(scan_dir=str(tmp_path / "nope"))
        assert scanner._scan_files() == []


class TestExtractMetadata:
    def test_doc_type_from_name(self):
        scanner = KnowledgeBaseScanner(scan_dir=".")
        meta = scanner._extract_metadata(Path("培养方案2024.pdf"))
        assert meta["doc_type"] == "training_plan"

    def test_student_level_from_name(self):
        scanner = KnowledgeBaseScanner(scan_dir=".")
        meta = scanner._extract_metadata(Path("研究生手册.docx"))
        assert meta["student_level"] == "graduate"

    def test_college_from_path(self):
        scanner = KnowledgeBaseScanner(scan_dir=".")
        meta = scanner._extract_metadata(Path("计算机学院/课程大纲.txt"))
        assert meta["college"] == "计算机学院"

    def test_college_from_nested_directory(self, tmp_path):
        # 真实语料布局：kb/graduate/计算机学院/培养方案/xxx.md，学院不在第一段
        scan_dir = tmp_path / "kb"
        target = scan_dir / "graduate" / "计算机学院" / "培养方案" / "计算机学院研究生培养方案.md"
        target.parent.mkdir(parents=True)
        target.write_text("内容")

        scanner = KnowledgeBaseScanner(scan_dir=str(scan_dir))
        meta = scanner._extract_metadata(target)
        assert meta["college"] == "计算机学院"
        assert meta["major"] is None

    def test_defaults(self):
        scanner = KnowledgeBaseScanner(scan_dir=".")
        meta = scanner._extract_metadata(Path("通用文件.txt"))
        assert meta["doc_type"] == "other"
        assert meta["student_level"] == "all"
        assert meta["college"] is None


class TestCalculateHash:
    def test_deterministic(self, tmp_path):
        f = tmp_path / "a.txt"
        f.write_text("内容")
        scanner = KnowledgeBaseScanner(scan_dir=".")
        assert scanner._calculate_hash(f) == scanner._calculate_hash(f)

    def test_differs_by_path(self, tmp_path):
        f1 = tmp_path / "a.txt"
        f2 = tmp_path / "b.txt"
        f1.write_text("x")
        f2.write_text("x")
        scanner = KnowledgeBaseScanner(scan_dir=".")
        assert scanner._calculate_hash(f1) != scanner._calculate_hash(f2)


class TestGetRegisteredPaths:
    def test_uninitialized_db_returns_empty(self, monkeypatch, tmp_path):
        # 数据库不可用（查询抛异常）且无扫描状态文件时优雅降级为空集合
        def boom():
            raise RuntimeError("数据库未初始化")

        monkeypatch.setattr(DatabaseFactory, "session_scope", boom)
        monkeypatch.setattr(KnowledgeBaseScanner, "STATE_FILE", str(tmp_path / "missing.json"))

        scanner = KnowledgeBaseScanner(scan_dir=".")
        assert scanner._get_registered_paths() == set()

    def test_merges_state_paths(self, state_path, tmp_path):
        state_path.write_text(json.dumps({"last_scan": None, "files": [str(tmp_path / "a.txt")]}))
        scanner = KnowledgeBaseScanner(scan_dir=".")
        assert str((tmp_path / "a.txt").resolve()) in scanner._get_registered_paths()


class TestBackfillMetadata:
    """老库（学院/专业列缺失）的元数据补齐。"""

    def _register(self, target: Path):
        with DatabaseFactory.session_scope() as session:
            session.add(
                Document(
                    filename=target.name,
                    original_filename=target.name,
                    file_path=str(target),
                    doc_type="other",
                    status="pending",
                )
            )

    def test_fills_missing_college_and_major(self, db, tmp_path):
        scan_dir = tmp_path / "kb"
        (scan_dir / "计算机学院").mkdir(parents=True)
        target = scan_dir / "计算机学院" / "人工智能专业培养方案.pdf"
        target.write_text("内容")
        self._register(target)

        scanner = KnowledgeBaseScanner(scan_dir=str(scan_dir), auto_index=False)
        assert scanner._backfill_metadata(scanner._scan_files()) == 1

        with DatabaseFactory.session_scope() as session:
            document = session.query(Document).one()
            assert document.college == "计算机学院"
            assert document.major == "人工智能"
            assert document.doc_type == "training_plan"

    def test_second_run_changes_nothing(self, db, tmp_path):
        scan_dir = tmp_path / "kb"
        scan_dir.mkdir()
        target = scan_dir / "学生手册.pdf"
        target.write_text("内容")
        self._register(target)

        scanner = KnowledgeBaseScanner(scan_dir=str(scan_dir), auto_index=False)
        files = scanner._scan_files()
        scanner._backfill_metadata(files)

        assert scanner._backfill_metadata(files) == 0

    def test_clears_wrong_college_for_corpus_files(self, db, tmp_path):
        # 历史值把「专升本」当成了学院（办学形式不是学院），推断为「无」时应清掉
        scan_dir = tmp_path / "kb"
        (scan_dir / "专升本").mkdir(parents=True)
        target = scan_dir / "专升本" / "人工智能专业（专升本)培养方案.pdf"
        target.write_text("内容")
        self._register(target)
        with DatabaseFactory.session_scope() as session:
            document = session.query(Document).one()
            document.college = "专升本"

        scanner = KnowledgeBaseScanner(scan_dir=str(scan_dir), auto_index=False)
        assert scanner._backfill_metadata(scanner._scan_files()) == 1

        with DatabaseFactory.session_scope() as session:
            document = session.query(Document).one()
            assert document.college is None
            assert document.major == "人工智能"

    def test_keeps_user_metadata_for_uploads(self, db, tmp_path):
        # uploads 目录下元数据由用户指定，扫描推理只补空值、不覆盖已有值
        scan_dir = tmp_path / "kb"
        (scan_dir / "uploads").mkdir(parents=True)
        target = scan_dir / "uploads" / "人工智能专业培养方案.pdf"
        target.write_text("内容")
        self._register(target)
        with DatabaseFactory.session_scope() as session:
            document = session.query(Document).one()
            document.college = "法学院"

        scanner = KnowledgeBaseScanner(scan_dir=str(scan_dir), auto_index=False)
        scanner._backfill_metadata(scanner._scan_files())

        with DatabaseFactory.session_scope() as session:
            document = session.query(Document).one()
            assert document.college == "法学院"
            assert document.major == "人工智能"

    def test_unregistered_files_are_ignored(self, db, tmp_path):
        scan_dir = tmp_path / "kb"
        scan_dir.mkdir()
        (scan_dir / "学生手册.pdf").write_text("内容")

        scanner = KnowledgeBaseScanner(scan_dir=str(scan_dir), auto_index=False)
        assert scanner._backfill_metadata(scanner._scan_files()) == 0

    def test_database_failure_is_tolerated(self, monkeypatch, tmp_path):
        def boom():
            raise RuntimeError("数据库不可用")

        monkeypatch.setattr(DatabaseFactory, "session_scope", boom)
        scanner = KnowledgeBaseScanner(scan_dir=str(tmp_path), auto_index=False)

        assert (
            scanner._backfill_metadata([{"key": "x", "metadata": {"college": "计算机学院"}}]) == 0
        )


class TestScanAndIndex:
    def test_no_register_when_auto_index_false(self, tmp_path, monkeypatch):
        scan_dir = tmp_path / "kb"
        scan_dir.mkdir()
        (scan_dir / "政策规定.txt").write_text("内容")
        scanner = KnowledgeBaseScanner(scan_dir=str(scan_dir), auto_index=False)
        monkeypatch.setattr(scanner, "_get_registered_paths", lambda: set())
        result = scanner.scan_and_index()
        assert result["total_files"] == 1
        assert result["new_files"] == 1
        assert result["success"] == 0
        assert result["skipped"] == 0

    def test_incremental_skip_registered(self, tmp_path, monkeypatch):
        scan_dir = tmp_path / "kb"
        scan_dir.mkdir()
        (scan_dir / "通知.txt").write_text("内容")
        scanner = KnowledgeBaseScanner(scan_dir=str(scan_dir), auto_index=False)
        files = scanner._scan_files()
        registered = {f["key"] for f in files}
        monkeypatch.setattr(scanner, "_get_registered_paths", lambda: registered)
        result = scanner.scan_and_index()
        assert result["new_files"] == 0
        assert result["skipped"] == 1

    def test_full_flow_registers_and_persists(self, db, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        scan_dir = tmp_path / "kb"
        scan_dir.mkdir()
        (scan_dir / "奖学金申请办法.txt").write_text("奖学金申请办法正文")

        scanner = KnowledgeBaseScanner(scan_dir=str(scan_dir), auto_index=True)
        state_path = tmp_path / ".scan_state.json"
        monkeypatch.setattr(KnowledgeBaseScanner, "STATE_FILE", str(state_path))

        first = scanner.scan_and_index()
        assert first["new_files"] == 1
        assert first["success"] == 1
        assert first["failed"] == 0

        # 状态已持久化，二次扫描无新增
        second = scanner.scan_and_index()
        assert second["new_files"] == 0
        assert second["skipped"] == 1

        # 文档已登记为待索引，且指向知识库原始文件（不再复制副本）
        from app.models import Document

        with DatabaseFactory.session_scope() as session:
            doc = session.query(Document).first()
            assert doc is not None
            assert doc.status == "pending"
            assert doc.chunk_count == 0
            assert Path(doc.file_path) == scan_dir / "奖学金申请办法.txt"
            assert doc.doc_type == "other"


class TestGetScanStatus:
    def test_status(self, state_path):
        scanner = KnowledgeBaseScanner(scan_dir="kb")
        assert scanner.get_scan_status() == {
            "scan_dir": "kb",
            "last_scan": None,
            "total_files": 0,
        }


class TestGlobals:
    def test_get_scanner_singleton(self):
        assert get_scanner() is get_scanner()

    def test_scan_knowledge_base(self, monkeypatch):
        from app.services import scanner_service

        stub = KnowledgeBaseScanner(scan_dir="nonexistent_scan_dir_xyz", auto_index=False)
        monkeypatch.setattr(scanner_service, "_scanner", stub)
        monkeypatch.setattr(stub, "_get_registered_paths", lambda: set())
        result = scan_knowledge_base()
        assert result["total_files"] == 0
