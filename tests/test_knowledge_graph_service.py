"""app/services/knowledge_graph_service.py 确定性单测。

图谱服务把知识库文档表当作唯一事实源：用 sqlite 内存库写入文档，验证建图与查询。
"""

import pytest

from app.core import ConfigFactory
from app.core.database import DatabaseFactory
from app.models import Document
from app.services.knowledge_graph_service import KnowledgeGraphService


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
def graph():
    """保证全局图谱（服务使用的单例）在用例前后都是空图，避免互相污染。"""
    instance = KnowledgeGraphService.get_graph()
    instance.clear()
    yield instance
    instance.clear()


def add_document(**overrides) -> int:
    """写入一条 documents 记录，返回自增 id。"""
    payload = {
        "filename": "人工智能专业培养方案.pdf",
        "original_filename": "人工智能专业培养方案.pdf",
        "file_path": "knowledge_base/人工智能专业培养方案.pdf",
        "doc_type": "training_plan",
        "student_level": "undergraduate",
        "college": "计算机学院",
        "major": "人工智能",
        "chunk_count": 12,
        "status": "completed",
    }
    payload.update(overrides)

    with DatabaseFactory.session_scope() as session:
        document = Document(**payload)
        session.add(document)
        session.flush()
        return document.id


class TestRebuildFromCorpus:
    def test_builds_graph_from_documents(self, db):
        add_document()
        add_document(
            filename="学生手册.pdf",
            file_path="knowledge_base/学生手册.pdf",
            doc_type="student_handbook",
            college=None,
            major=None,
            chunk_count=0,
        )

        overview = KnowledgeGraphService.rebuild_from_corpus()

        assert overview["node_counts"] == {
            "document": 2,
            "doc_type": 2,
            "college": 1,
            "major": 1,
        }
        assert graph_nodes() == {
            "document::1",
            "document::2",
            "doc_type::training_plan",
            "doc_type::student_handbook",
            "college::计算机学院",
            "major::人工智能",
        }

    def test_document_node_carries_real_chunk_count(self, db):
        add_document(chunk_count=7)

        KnowledgeGraphService.rebuild_from_corpus()

        node = KnowledgeGraphService.get_graph().get_entity("document::1")
        assert node.properties["chunk_count"] == 7
        assert node.properties["status"] == "completed"

    def test_archived_documents_are_excluded(self, db):
        add_document()
        add_document(status="archived", file_path="knowledge_base/已归档.pdf")

        # 仅未归档的那份参与建图：1 文档 + 1 文档类型 + 1 学院 + 1 专业
        assert KnowledgeGraphService.rebuild_from_corpus()["total_nodes"] == 4

    def test_empty_knowledge_base_gives_empty_graph(self, db):
        overview = KnowledgeGraphService.rebuild_from_corpus()

        assert overview == {
            "node_counts": {},
            "relation_counts": {},
            "total_nodes": 0,
            "total_relations": 0,
        }

    def test_rebuild_replaces_previous_graph(self, db):
        add_document()
        KnowledgeGraphService.rebuild_from_corpus()

        with DatabaseFactory.session_scope() as session:
            session.query(Document).delete()

        assert KnowledgeGraphService.rebuild_from_corpus()["total_nodes"] == 0

    def test_database_failure_keeps_graph_empty(self, monkeypatch, graph):
        def boom(cls):
            raise RuntimeError("数据库不可用")

        monkeypatch.setattr(KnowledgeGraphService, "_load_corpus", classmethod(boom))

        assert KnowledgeGraphService.rebuild_from_corpus()["total_nodes"] == 0
        assert graph.entities == {}


class TestQueries:
    @pytest.fixture
    def built_graph(self, graph):
        graph.build_from_documents(
            [
                {
                    "doc_id": 1,
                    "source_file": "人工智能专业培养方案.pdf",
                    "doc_type": "training_plan",
                    "college": "计算机学院",
                    "major": "人工智能",
                    "chunk_count": 12,
                },
                {
                    "doc_id": 2,
                    "source_file": "人工智能专业课程大纲.pdf",
                    "doc_type": "course_outline",
                    "college": "计算机学院",
                    "major": "人工智能",
                    "chunk_count": 3,
                },
            ]
        )
        return graph

    def test_overview(self, built_graph):
        overview = KnowledgeGraphService.overview()
        assert overview["node_counts"] == {"document": 2, "doc_type": 2, "college": 1, "major": 1}

    def test_search_nodes_returns_plain_dicts(self, built_graph):
        assert KnowledgeGraphService.search_nodes("计算机学院", node_type="college") == [
            {
                "id": "college::计算机学院",
                "name": "计算机学院",
                "type": "college",
                "properties": {"document_count": 2},
            }
        ]

    def test_get_neighbors(self, built_graph):
        subgraph = KnowledgeGraphService.get_neighbors("major::人工智能", depth=1)
        assert {node["id"] for node in subgraph["nodes"]} == {
            "major::人工智能",
            "college::计算机学院",
            "document::1",
            "document::2",
        }

    def test_major_info_lists_real_documents(self, built_graph):
        info = KnowledgeGraphService.major_info("人工智能")

        assert info["name"] == "人工智能"
        assert info["college"] == "计算机学院"
        assert info["document_count"] == 2
        assert [doc["name"] for doc in info["documents"]] == [
            "人工智能专业培养方案.pdf",
            "人工智能专业课程大纲.pdf",
        ]
        assert info["documents"][0]["chunk_count"] == 12

    def test_major_info_not_found(self, graph):
        assert KnowledgeGraphService.major_info("不存在的专业") == {
            "error": "未找到专业: 不存在的专业"
        }


class TestLazyBuild:
    """图谱为空时按需构建（脚本/CLI 未走 lifespan 的场景）。"""

    def test_major_info_builds_from_corpus_on_demand(self, db, graph):
        add_document()

        info = KnowledgeGraphService.major_info("人工智能")

        assert info["college"] == "计算机学院"
        assert info["document_count"] == 1

    def test_search_nodes_builds_on_demand(self, db, graph):
        add_document()

        assert [
            node["name"] for node in KnowledgeGraphService.search_nodes("人工智能", "major")
        ] == ["人工智能"]

    def test_no_rebuild_when_graph_already_has_nodes(self, graph, monkeypatch):
        graph.build_from_documents([{"doc_id": 1, "source_file": "a.pdf"}])
        loads = []

        def fake_load(cls):
            loads.append(1)
            return []

        monkeypatch.setattr(KnowledgeGraphService, "_load_corpus", classmethod(fake_load))

        KnowledgeGraphService.overview()
        KnowledgeGraphService.search_nodes()

        assert loads == []

    def test_bootstraps_database_when_not_initialized(self, monkeypatch, graph):
        """进程没走应用启动流程（未初始化数据库）时，按需构建会先引导数据库。"""
        monkeypatch.setattr(DatabaseFactory, "_engine", None)
        monkeypatch.setattr(DatabaseFactory, "_session_factory", None)
        monkeypatch.setattr(DatabaseFactory, "_initialized", False)
        monkeypatch.setattr(
            ConfigFactory,
            "load",
            classmethod(lambda cls, *args, **kwargs: _InMemoryConfig()),
        )

        try:
            overview = KnowledgeGraphService.overview()  # 触发引导 + 建图
            assert DatabaseFactory._initialized is True
            assert overview["total_nodes"] == 0
        finally:
            DatabaseFactory.close()
            monkeypatch.setattr(DatabaseFactory, "_engine", None)
            monkeypatch.setattr(DatabaseFactory, "_session_factory", None)
            monkeypatch.setattr(DatabaseFactory, "_initialized", False)


class _InMemoryConfig:
    """把数据库指向内存库的配置替身（测试引导逻辑，不碰真实文件）。"""

    def get(self, key: str, default=None):
        return "sqlite:///:memory:" if key == "database.url" else default


def graph_nodes() -> set:
    """当前全局图谱的节点 id 集合。"""
    return set(KnowledgeGraphService.get_graph().entities)
