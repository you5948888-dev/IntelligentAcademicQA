"""app/knowledge_graph/neo4j_manager.py 确定性单测（使用假 driver 桩）。"""

import sys
import types

import pytest

from app.knowledge_graph.neo4j_manager import (
    Entity,
    EntityType,
    Neo4jManager,
    Relation,
    RelationType,
    init_neo4j_with_sample_data,
    neo4j_manager,
)


class FakeResult:
    def __init__(self, records=None):
        self.records = list(records) if records is not None else []

    def __iter__(self):
        return iter(self.records)

    def single(self):
        return self.records[0] if self.records else None


class FakeSession:
    def __init__(self, results=None, side_effect=None):
        self.results = list(results) if results is not None else []
        self.side_effect = side_effect
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def run(self, query, **params):
        self.calls.append((query, params))
        if self.side_effect:
            raise self.side_effect
        return self.results.pop(0) if self.results else FakeResult()


class FakeDriver:
    def __init__(self, sessions=None):
        self._sessions = list(sessions) if sessions is not None else []
        self.closed = False

    def session(self):
        return self._sessions.pop(0) if self._sessions else FakeSession()

    def close(self):
        self.closed = True


@pytest.fixture
def manager(monkeypatch):
    monkeypatch.setattr(Neo4jManager, "_instance", None)
    m = Neo4jManager()
    m.driver = None
    return m


class TestEnums:
    def test_entity_types(self):
        assert EntityType.COLLEGE == "College"
        assert EntityType.MAJOR == "Major"
        assert EntityType.COURSE == "Course"
        assert EntityType.DEGREE == "Degree"
        assert EntityType.POLICY == "Policy"

    def test_relation_types(self):
        assert RelationType.BELONGS_TO == "BELONGS_TO"
        assert RelationType.CONTAINS == "CONTAINS"
        assert RelationType.REQUIRES == "REQUIRES"
        assert RelationType.PREREQUISITE == "PREREQUISITE"
        assert RelationType.RELATES_TO == "RELATES_TO"


class TestDataclasses:
    def test_entity(self):
        e = Entity("e1", EntityType.MAJOR, "人工智能", {"level": "undergraduate"})
        assert e.id == "e1"
        assert e.type == EntityType.MAJOR
        assert e.name == "人工智能"
        assert e.properties == {"level": "undergraduate"}

    def test_relation(self):
        r = Relation("a", "b", RelationType.CONTAINS, {"order": 1})
        assert r.source_id == "a"
        assert r.target_id == "b"
        assert r.type == RelationType.CONTAINS
        assert r.properties == {"order": 1}


class TestSingleton:
    def test_same_instance(self, monkeypatch):
        monkeypatch.setattr(Neo4jManager, "_instance", None)
        m1 = Neo4jManager()
        m2 = Neo4jManager()
        assert m1 is m2

    def test_init_only_once(self, monkeypatch):
        monkeypatch.setattr(Neo4jManager, "_instance", None)
        m1 = Neo4jManager()
        m1.driver = "dummy"
        m2 = Neo4jManager()
        assert m2.driver == "dummy"

    def test_global_instance(self):
        assert isinstance(neo4j_manager, Neo4jManager)


def make_fake_neo4j_module(driver_factory):
    fake_mod = types.ModuleType("neo4j")
    fake_mod.GraphDatabase = types.SimpleNamespace(driver=driver_factory)
    return fake_mod


class TestConnect:
    def test_success(self, manager, monkeypatch):
        captured = {}

        def driver_factory(uri, auth=None):
            captured["uri"] = uri
            captured["auth"] = auth
            return FakeDriver([FakeSession([FakeResult()])])

        monkeypatch.setitem(sys.modules, "neo4j", make_fake_neo4j_module(driver_factory))
        manager.connect("bolt://localhost:7687", "neo4j", "pw")
        assert manager.driver is not None
        assert captured["uri"] == "bolt://localhost:7687"
        assert captured["auth"] == ("neo4j", "pw")

    def test_import_error_raises(self, manager, monkeypatch):
        monkeypatch.setitem(sys.modules, "neo4j", None)
        with pytest.raises(ImportError):
            manager.connect()

    def test_connection_error_raises(self, manager, monkeypatch):
        def driver_factory(uri, auth=None):
            raise ConnectionError("connection refused")

        monkeypatch.setitem(sys.modules, "neo4j", make_fake_neo4j_module(driver_factory))
        with pytest.raises(ConnectionError):
            manager.connect()
        assert manager.driver is None


class TestClose:
    def test_close_closes_driver(self, manager):
        driver = FakeDriver()
        manager.driver = driver
        manager.close()
        assert driver.closed is True

    def test_close_without_driver(self, manager):
        manager.driver = None
        manager.close()  # 不应抛异常


class TestIsConnected:
    def test_no_driver(self, manager):
        manager.driver = None
        assert manager.is_connected() is False

    def test_connected(self, manager):
        manager.driver = FakeDriver([FakeSession([FakeResult()])])
        assert manager.is_connected() is True

    def test_session_error(self, manager):
        manager.driver = FakeDriver([FakeSession(side_effect=RuntimeError("boom"))])
        assert manager.is_connected() is False


class TestCreateEntity:
    def test_success(self, manager):
        session = FakeSession()
        manager.driver = FakeDriver([session])
        entity = Entity("e1", EntityType.MAJOR, "人工智能", {"level": "undergraduate"})
        assert manager.create_entity(entity) is True
        query, params = session.calls[0]
        assert params["id"] == "e1"
        assert params["name"] == "人工智能"
        assert params["properties"] == {"level": "undergraduate"}
        assert "Major" in query

    def test_failure(self, manager):
        manager.driver = FakeDriver([FakeSession(side_effect=RuntimeError("boom"))])
        entity = Entity("e1", EntityType.MAJOR, "人工智能", {})
        assert manager.create_entity(entity) is False


class TestGetEntity:
    def test_found(self, manager):
        node = {"id": "e1", "name": "人工智能", "level": "undergraduate"}
        record = {"n": node, "labels": ["Major"]}
        manager.driver = FakeDriver([FakeSession([FakeResult([record])])])
        info = manager.get_entity("e1")
        assert info["id"] == "e1"
        assert info["name"] == "人工智能"
        assert info["type"] == "Major"
        assert info["properties"]["level"] == "undergraduate"

    def test_not_found(self, manager):
        manager.driver = FakeDriver([FakeSession([FakeResult()])])
        assert manager.get_entity("nope") is None

    def test_exception_returns_none(self, manager):
        manager.driver = FakeDriver([FakeSession(side_effect=RuntimeError("boom"))])
        assert manager.get_entity("e1") is None


class TestFindEntitiesByName:
    def test_with_type(self, manager):
        node = {"id": "e1", "name": "人工智能"}
        record = {"n": node, "labels": ["Major"]}
        session = FakeSession([FakeResult([record, record])])
        manager.driver = FakeDriver([session])
        found = manager.find_entities_by_name("人工", entity_type="Major")
        assert len(found) == 2
        assert found[0]["id"] == "e1"
        assert found[0]["name"] == "人工智能"
        assert found[0]["type"] == "Major"
        query, params = session.calls[0]
        assert params["name"] == "人工"
        assert "Major" in query

    def test_without_type(self, manager):
        node = {"id": "e1", "name": "人工智能"}
        record = {"n": node, "labels": []}
        manager.driver = FakeDriver([FakeSession([FakeResult([record])])])
        found = manager.find_entities_by_name("人工")
        assert found[0]["type"] == "Unknown"

    def test_empty(self, manager):
        manager.driver = FakeDriver([FakeSession([FakeResult()])])
        assert manager.find_entities_by_name("x") == []

    def test_exception_returns_empty(self, manager):
        manager.driver = FakeDriver([FakeSession(side_effect=RuntimeError("boom"))])
        assert manager.find_entities_by_name("x") == []


class TestCreateRelation:
    def test_success(self, manager):
        session = FakeSession()
        manager.driver = FakeDriver([session])
        rel = Relation("a", "b", RelationType.CONTAINS, {"order": 1})
        assert manager.create_relation(rel) is True
        query, params = session.calls[0]
        assert params["source_id"] == "a"
        assert params["target_id"] == "b"
        assert params["properties"] == {"order": 1}
        assert "CONTAINS" in query

    def test_failure(self, manager):
        manager.driver = FakeDriver([FakeSession(side_effect=RuntimeError("boom"))])
        assert manager.create_relation(Relation("a", "b", RelationType.CONTAINS, {})) is False


class TestGetRelatedEntities:
    def make_record(self, name, relation_type="CONTAINS"):
        node = {"id": "m1", "name": name}
        return {"m": node, "relation_type": relation_type, "relation": {}}

    def test_outgoing_with_type(self, manager):
        record = self.make_record("数据结构")
        manager.driver = FakeDriver([FakeSession([FakeResult([record])])])
        related = manager.get_related_entities("n1", relation_type="CONTAINS", direction="outgoing")
        assert related[0]["id"] == "m1"
        assert related[0]["name"] == "数据结构"
        assert related[0]["relation_type"] == "CONTAINS"

    def test_incoming_with_type(self, manager):
        record = self.make_record("人工智能", "BELONGS_TO")
        session = FakeSession([FakeResult([record])])
        manager.driver = FakeDriver([session])
        related = manager.get_related_entities(
            "n1", relation_type="BELONGS_TO", direction="incoming"
        )
        assert related[0]["name"] == "人工智能"
        query, _ = session.calls[0]
        assert "BELONGS_TO" in query

    def test_incoming_without_type(self, manager):
        record = self.make_record("人工智能", "BELONGS_TO")
        manager.driver = FakeDriver([FakeSession([FakeResult([record])])])
        related = manager.get_related_entities("n1", direction="incoming")
        assert related[0]["name"] == "人工智能"
        assert related[0]["relation_type"] == "BELONGS_TO"

    def test_both_with_type(self, manager):
        record = self.make_record("操作系统", "PREREQUISITE")
        manager.driver = FakeDriver([FakeSession([FakeResult([record])])])
        related = manager.get_related_entities("n1", relation_type="PREREQUISITE", direction="both")
        assert related[0]["name"] == "操作系统"

    def test_both_without_type(self, manager):
        record = self.make_record("操作系统", "PREREQUISITE")
        session = FakeSession([FakeResult([record])])
        manager.driver = FakeDriver([session])
        related = manager.get_related_entities("n1", direction="both")
        assert related[0]["name"] == "操作系统"
        query, _ = session.calls[0]
        assert "PREREQUISITE" not in query

    def test_empty(self, manager):
        manager.driver = FakeDriver([FakeSession([FakeResult()])])
        assert manager.get_related_entities("n1") == []

    def test_exception_returns_empty(self, manager):
        manager.driver = FakeDriver([FakeSession(side_effect=RuntimeError("boom"))])
        assert manager.get_related_entities("n1") == []


class TestGetMajorInfo:
    def test_found(self, manager):
        major = {"id": "m1", "name": "人工智能", "required_credits": 160}
        college = {"id": "c1", "name": "计算机学院"}
        courses = [
            {"name": "数据结构", "credits": 4, "type": "required", "semester": "3"},
            {"name": "机器学习", "credits": 3, "type": "required", "semester": "6"},
        ]
        record = {"m": major, "c": college, "courses": courses}
        manager.driver = FakeDriver([FakeSession([FakeResult([record])])])
        info = manager.get_major_info("人工智能")
        assert info["name"] == "人工智能"
        assert info["properties"]["required_credits"] == 160
        assert info["college"] == "计算机学院"
        assert len(info["courses"]) == 2
        assert info["courses"][0]["credits"] == 4
        assert info["courses"][1]["type"] == "required"

    def test_not_found(self, manager):
        manager.driver = FakeDriver([FakeSession([FakeResult()])])
        info = manager.get_major_info("不存在")
        assert "error" in info

    def test_no_college(self, manager):
        record = {"m": {"id": "m1", "name": "人工智能"}, "c": None, "courses": []}
        manager.driver = FakeDriver([FakeSession([FakeResult([record])])])
        info = manager.get_major_info("人工智能")
        assert info["college"] is None
        assert info["courses"] == []

    def test_exception_returns_error(self, manager):
        manager.driver = FakeDriver([FakeSession(side_effect=RuntimeError("boom"))])
        assert "error" in manager.get_major_info("人工智能")


class TestCompareMajors:
    def test_found(self, manager):
        record = {
            "m1": {"id": "m1", "name": "人工智能", "required_credits": 160},
            "courses1": [{"name": "数据结构"}, {"name": "机器学习"}],
            "m2": {"id": "m2", "name": "软件工程", "required_credits": 150},
            "courses2": [{"name": "数据结构"}, {"name": "数据库"}],
        }
        manager.driver = FakeDriver([FakeSession([FakeResult([record])])])
        result = manager.compare_majors("人工智能", "软件工程")
        assert result["major1"]["name"] == "人工智能"
        assert result["major1"]["required_credits"] == 160
        assert result["major2"]["name"] == "软件工程"
        assert set(result["common_courses"]) == {"数据结构"}
        assert set(result["unique_to_major1"]) == {"机器学习"}
        assert set(result["unique_to_major2"]) == {"数据库"}

    def test_not_found(self, manager):
        manager.driver = FakeDriver([FakeSession([FakeResult()])])
        assert manager.compare_majors("a", "b") == {"error": "专业信息不完整"}

    def test_exception_returns_error(self, manager):
        manager.driver = FakeDriver([FakeSession(side_effect=RuntimeError("boom"))])
        assert "error" in manager.compare_majors("a", "b")


class TestGetCoursePath:
    def test_found(self, manager):
        record = {"course_path": ["数据结构", "操作系统"]}
        record2 = {"course_path": ["数据结构", "数据库"]}
        manager.driver = FakeDriver([FakeSession([FakeResult([record, record2])])])
        paths = manager.get_course_path("数据结构", "操作系统")
        assert paths == [["数据结构", "操作系统"], ["数据结构", "数据库"]]

    def test_exception_returns_empty(self, manager):
        manager.driver = FakeDriver([FakeSession(side_effect=RuntimeError("boom"))])
        assert manager.get_course_path("a", "b") == []


class TestGetStatistics:
    def test_statistics(self, manager):
        node_records = [{"label": ["Major"], "count": 5}, {"label": ["Course"], "count": 7}]
        rel_records = [{"type": "CONTAINS", "count": 11}, {"type": "PREREQUISITE", "count": 4}]
        session = FakeSession([FakeResult(node_records), FakeResult(rel_records)])
        manager.driver = FakeDriver([session])
        stats = manager.get_statistics()
        assert stats["node_counts"] == {"Major": 5, "Course": 7}
        assert stats["relation_counts"] == {"CONTAINS": 11, "PREREQUISITE": 4}
        assert stats["total_nodes"] == 12
        assert stats["total_relations"] == 15

    def test_exception_returns_error(self, manager):
        manager.driver = FakeDriver([FakeSession(side_effect=RuntimeError("boom"))])
        assert "error" in manager.get_statistics()


class TestClearProjectData:
    def test_success(self, manager):
        manager.driver = FakeDriver([FakeSession()])
        assert manager.clear_project_data("proj") is True

    def test_failure(self, manager):
        manager.driver = FakeDriver([FakeSession(side_effect=RuntimeError("boom"))])
        assert manager.clear_project_data("proj") is False


class TestInitSampleData:
    def test_connect_failure_returns_false(self, monkeypatch):
        def raise_connect(self):
            raise RuntimeError("neo4j down")

        monkeypatch.setattr(Neo4jManager, "connect", raise_connect)
        assert init_neo4j_with_sample_data("proj") is False

    def test_success_populates_data(self, monkeypatch):
        mgr = Neo4jManager()
        created = {"entities": [], "relations": []}
        monkeypatch.setattr(mgr, "connect", lambda: None)
        monkeypatch.setattr(mgr, "clear_project_data", lambda project: True)
        monkeypatch.setattr(
            mgr, "create_entity", lambda e, project: created["entities"].append(e) or True
        )
        monkeypatch.setattr(
            mgr, "create_relation", lambda r, project: created["relations"].append(r) or True
        )
        assert init_neo4j_with_sample_data("proj") is True
        assert len(created["entities"]) == 14  # 3 学院 + 4 专业 + 7 课程
        assert len(created["relations"]) == 19
        types = {e.type for e in created["entities"]}
        assert types == {EntityType.COLLEGE, EntityType.MAJOR, EntityType.COURSE}
