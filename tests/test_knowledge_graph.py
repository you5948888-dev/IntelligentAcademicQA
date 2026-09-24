"""app/knowledge_graph/__init__.py 内存知识图谱模块确定性单测。

图谱默认不内置示例数据：`KnowledgeGraph()` 是空图，真实节点由
`build_from_documents()` 依据知识库语料构建；需要固定数据时显式调用
`KnowledgeGraph.with_sample_data()`。
"""

import pytest

from app.knowledge_graph import (
    DOC_TYPE_LABELS,
    Entity,
    EntityType,
    KnowledgeGraph,
    Relation,
    RelationType,
    compare_majors,
    get_course_prerequisites,
    get_major_info,
    knowledge_graph,
    recommend_courses,
)

# 建图测试用的语料记录，字段与 documents 表保持一致。
CORPUS = [
    {
        "doc_id": 1,
        "source_file": "人工智能专业培养方案.pdf",
        "doc_type": "training_plan",
        "college": "计算机学院",
        "major": "人工智能",
        "student_level": "undergraduate",
        "chunk_count": 12,
        "status": "completed",
    },
    {
        "doc_id": 2,
        "source_file": "计算机科学与技术专业培养方案.pdf",
        "doc_type": "training_plan",
        "college": "计算机学院",
        "major": "计算机科学与技术",
        "chunk_count": 8,
        "status": "completed",
    },
    {
        "doc_id": 3,
        "source_file": "学生手册.pdf",
        "doc_type": "student_handbook",
        "college": None,
        "major": None,
    },
]


@pytest.fixture
def corpus_graph() -> KnowledgeGraph:
    """由真实语料记录构建的图谱（不含课程数据）。"""
    return KnowledgeGraph(CORPUS)


@pytest.fixture
def sample_graph() -> KnowledgeGraph:
    """固定示例图谱（含学院/专业/课程与先修关系）。"""
    return KnowledgeGraph.with_sample_data()


class TestEnums:
    def test_entity_types(self):
        assert EntityType.COLLEGE == "college"
        assert EntityType.MAJOR == "major"
        assert EntityType.COURSE == "course"
        assert EntityType.DEGREE == "degree"
        assert EntityType.POLICY == "policy"
        assert EntityType.DOCUMENT == "document"
        assert EntityType.DOC_TYPE == "doc_type"

    def test_relation_types(self):
        assert RelationType.BELONGS_TO == "belongs_to"
        assert RelationType.CONTAINS == "contains"
        assert RelationType.REQUIRES == "requires"
        assert RelationType.PREREQUISITE == "prerequisite"
        assert RelationType.RELATES_TO == "relates_to"

    def test_doc_type_labels_cover_service_enum(self):
        assert DOC_TYPE_LABELS["training_plan"] == "培养方案"
        assert DOC_TYPE_LABELS["student_handbook"] == "学生手册"
        assert DOC_TYPE_LABELS["other"] == "其他"


class TestDataclasses:
    def test_entity_default_properties(self):
        e = Entity("e1", EntityType.MAJOR, "人工智能")
        assert e.properties == {}

    def test_relation_default_properties(self):
        r = Relation("a", "b", RelationType.CONTAINS)
        assert r.properties == {}


class TestEmptyByDefault:
    """空图是默认状态：不编造任何专业信息。"""

    def test_fresh_graph_is_empty(self):
        kg = KnowledgeGraph()
        assert kg.entities == {}
        assert kg.relations == []
        assert kg.overview() == {
            "node_counts": {},
            "relation_counts": {},
            "total_nodes": 0,
            "total_relations": 0,
        }

    def test_empty_graph_reports_not_found(self):
        kg = KnowledgeGraph()
        assert kg.get_major_info("人工智能") == {"error": "未找到专业: 人工智能"}
        assert kg.recommend_courses("人工智能") == []
        assert kg.get_course_prerequisites("机器学习") == []

    def test_global_instance_is_a_graph(self):
        assert isinstance(knowledge_graph, KnowledgeGraph)


class TestBuildFromDocuments:
    """语料建图：节点/关系/计数与字段来源。"""

    def test_creates_document_and_category_nodes(self, corpus_graph):
        assert set(corpus_graph.entities) == {
            "document::1",
            "document::2",
            "document::3",
            "doc_type::training_plan",
            "doc_type::student_handbook",
            "college::计算机学院",
            "major::人工智能",
            "major::计算机科学与技术",
        }

    def test_overview_counts(self, corpus_graph):
        overview = corpus_graph.overview()
        assert overview["node_counts"] == {
            "document": 3,
            "doc_type": 2,
            "college": 1,
            "major": 2,
        }
        # 3 条 document->doc_type + 2 条 major->college = 5 条 belongs_to
        assert overview["relation_counts"] == {"belongs_to": 5, "relates_to": 4}
        assert overview["total_nodes"] == 8
        assert overview["total_relations"] == 9

    def test_document_node_keeps_real_properties(self, corpus_graph):
        node = corpus_graph.get_entity("document::1")
        assert node.name == "人工智能专业培养方案.pdf"
        assert node.properties["doc_id"] == 1
        assert node.properties["chunk_count"] == 12
        assert node.properties["status"] == "completed"

    def test_category_node_accumulates_document_count(self, corpus_graph):
        assert corpus_graph.get_entity("college::计算机学院").properties["document_count"] == 2
        assert corpus_graph.get_entity("doc_type::training_plan").properties["document_count"] == 2
        assert corpus_graph.get_entity("major::人工智能").properties["document_count"] == 1

    def test_category_node_uses_chinese_label(self, corpus_graph):
        assert corpus_graph.get_entity("doc_type::training_plan").name == "培养方案"
        assert corpus_graph.get_entity("college::计算机学院").name == "计算机学院"

    def test_unknown_doc_type_falls_back_to_raw_value(self):
        kg = KnowledgeGraph()
        kg.build_from_documents([{"doc_id": 1, "source_file": "a.pdf", "doc_type": "unknown"}])
        assert kg.get_entity("doc_type::unknown").name == "unknown"

    def test_major_belongs_to_college_only_once(self, corpus_graph):
        belongs = [
            relation
            for relation in corpus_graph.relations
            if relation.type == RelationType.BELONGS_TO and relation.source_id.startswith("major::")
        ]
        assert [(r.source_id, r.target_id) for r in belongs] == [
            ("major::人工智能", "college::计算机学院"),
            ("major::计算机科学与技术", "college::计算机学院"),
        ]

    def test_skips_records_without_id_or_file_name(self):
        kg = KnowledgeGraph()
        kg.build_from_documents(
            [
                {"doc_id": None, "source_file": "a.pdf"},
                {"doc_id": 1, "source_file": ""},
                {"doc_id": 2, "filename": "b.pdf"},
            ]
        )
        assert set(kg.entities) == {"document::2", "doc_type::other"}

    def test_rebuild_replaces_previous_graph(self, corpus_graph):
        corpus_graph.build_from_documents(
            [{"doc_id": 9, "filename": "通知.pdf", "doc_type": "notice"}]
        )
        assert set(corpus_graph.entities) == {"document::9", "doc_type::notice"}
        assert corpus_graph.overview()["total_relations"] == 1

    def test_clear_empties_graph(self, corpus_graph):
        corpus_graph.clear()
        assert corpus_graph.entities == {}
        assert corpus_graph.relations == []


class TestSearchNodes:
    def test_search_all_nodes_sorted(self, corpus_graph):
        nodes = corpus_graph.search_nodes()
        assert len(nodes) == 8
        assert [n.type.value for n in nodes] == sorted(n.type.value for n in nodes)

    def test_search_by_keyword(self, corpus_graph):
        assert [n.name for n in corpus_graph.search_nodes("计算机")] == [
            "计算机学院",
            "计算机科学与技术专业培养方案.pdf",
            "计算机科学与技术",
        ]

    def test_search_by_node_type(self, corpus_graph):
        assert [n.name for n in corpus_graph.search_nodes(node_type="major")] == [
            "人工智能",
            "计算机科学与技术",
        ]

    def test_search_respects_limit(self, corpus_graph):
        nodes = corpus_graph.search_nodes("计算机", limit=1)
        assert [n.name for n in nodes] == ["计算机学院"]

    def test_search_no_match(self, corpus_graph):
        assert corpus_graph.search_nodes("量子计算") == []


class TestGetNeighbors:
    def test_depth_one_returns_direct_neighbors(self, corpus_graph):
        subgraph = corpus_graph.get_neighbors("major::人工智能", depth=1)
        assert subgraph["root"] == "major::人工智能"
        assert {n["id"] for n in subgraph["nodes"]} == {
            "major::人工智能",
            "document::1",
            "college::计算机学院",
        }
        assert {(e["source"], e["target"], e["type"]) for e in subgraph["edges"]} == {
            ("document::1", "major::人工智能", "relates_to"),
            ("major::人工智能", "college::计算机学院", "belongs_to"),
        }

    def test_depth_two_expands_further(self, corpus_graph):
        subgraph = corpus_graph.get_neighbors("major::人工智能", depth=2)
        ids = {n["id"] for n in subgraph["nodes"]}
        assert {
            "document::1",
            "document::2",
            "college::计算机学院",
            "doc_type::training_plan",
        } <= ids
        # 边不重复
        edge_keys = [(e["source"], e["target"], e["type"]) for e in subgraph["edges"]]
        assert len(edge_keys) == len(set(edge_keys))

    def test_nodes_sorted_for_stable_output(self, corpus_graph):
        subgraph = corpus_graph.get_neighbors("college::计算机学院", depth=2)
        ids = [n["id"] for n in subgraph["nodes"]]
        assert ids == sorted(ids)

    def test_missing_node_returns_empty_subgraph(self, corpus_graph):
        assert corpus_graph.get_neighbors("ghost") == {"root": "ghost", "nodes": [], "edges": []}


class TestKnowledgeGraph:
    """示例图谱上的实体/关系查询行为。"""

    def test_with_sample_data(self):
        kg = KnowledgeGraph.with_sample_data()
        assert len(kg.entities) == 8  # 2 学院 + 3 专业 + 3 课程
        assert len(kg.relations) == 8

    def test_get_entity(self, sample_graph):
        assert sample_graph.get_entity("major_ai").name == "人工智能"
        assert sample_graph.get_entity("not_exists") is None

    def test_add_relation(self, sample_graph):
        r = Relation("major_ai", "major_cs", RelationType.RELATES_TO)
        sample_graph.add_relation(r)
        assert sample_graph.relations[-1] is r

    def test_find_entities_by_name(self, sample_graph):
        found = sample_graph.find_entities_by_name("人工")
        assert len(found) == 1
        assert found[0].id == "major_ai"
        assert sample_graph.find_entities_by_name("不存在的专业") == []

    def test_find_entities_by_type_ignores_other_types(self, corpus_graph):
        # 「人工智能」同时命中专业节点与文档节点，按类型过滤后互不干扰
        assert [e.id for e in corpus_graph.find_entities_by_type("人工智能", EntityType.MAJOR)] == [
            "major::人工智能"
        ]
        assert [
            e.id for e in corpus_graph.find_entities_by_type("人工智能", EntityType.DOCUMENT)
        ] == ["document::1"]
        assert corpus_graph.find_entities_by_type("人工智能", EntityType.COURSE) == []

    def test_get_related_outgoing(self, sample_graph):
        related = sample_graph.get_related_entities("major_ai")
        assert len(related) == 3  # BELONGS_TO 学院 + CONTAINS 课程 x2
        names = {r["entity"].name for r in related}
        assert names == {"计算机学院", "机器学习", "深度学习"}

    def test_get_related_outgoing_filtered(self, sample_graph):
        related = sample_graph.get_related_entities("major_ai", RelationType.CONTAINS)
        assert len(related) == 2
        assert all(r["relation"] == "contains" for r in related)

    def test_get_related_incoming(self, sample_graph):
        related = sample_graph.get_related_entities("college_cs")
        assert len(related) == 3
        assert all(r["relation"] == "inverse_belongs_to" for r in related)

    def test_get_related_incoming_filtered(self, sample_graph):
        related = sample_graph.get_related_entities("college_cs", RelationType.BELONGS_TO)
        assert len(related) == 3

    def test_get_related_skips_missing_entity(self, sample_graph):
        sample_graph.add_relation(Relation("major_ai", "ghost", RelationType.RELATES_TO))
        related = sample_graph.get_related_entities("major_ai")
        assert len(related) == 3  # ghost 实体不存在被跳过

    def test_get_major_info(self, sample_graph):
        info = sample_graph.get_major_info("人工智能")
        assert info["id"] == "major_ai"
        assert info["name"] == "人工智能"
        assert info["college"] == "计算机学院"
        assert len(info["courses"]) == 2
        assert info["courses"][0]["credits"] == 3

    def test_get_major_info_not_found(self, sample_graph):
        assert "error" in sample_graph.get_major_info("不存在")

    def test_get_major_info_without_college(self, sample_graph):
        sample_graph.add_entity(Entity("major_new", EntityType.MAJOR, "新专业", {}))
        info = sample_graph.get_major_info("新专业")
        assert info["college"] is None
        assert info["courses"] == []

    def test_get_course_prerequisites(self, sample_graph):
        prereqs = sample_graph.get_course_prerequisites("机器学习")
        assert set(prereqs) == {"数据结构", "深度学习"}

    def test_get_course_prerequisites_not_found(self, sample_graph):
        assert sample_graph.get_course_prerequisites("不存在的课") == []

    def test_compare_majors(self, sample_graph):
        result = sample_graph.compare_majors("人工智能", "软件工程")
        assert result["comparison"]["same_college"] is True
        assert result["comparison"]["credit_diff"] == 0

    def test_compare_majors_error(self, sample_graph):
        assert sample_graph.compare_majors("人工智能", "不存在") == {"error": "专业信息不完整"}

    def test_recommend_courses(self, sample_graph):
        recommended = sample_graph.recommend_courses("人工智能")
        assert [c["name"] for c in recommended] == ["深度学习"]
        assert recommended[0]["semester"] == "7"

    def test_recommend_courses_with_interests(self, sample_graph):
        recommended = sample_graph.recommend_courses("人工智能", interests=["深度"])
        assert len(recommended) == 1
        assert recommended[0]["name"] == "深度学习"

    def test_recommend_courses_with_interests_no_match(self, sample_graph):
        assert sample_graph.recommend_courses("人工智能", interests=["量子"]) == []

    def test_recommend_courses_not_found(self, sample_graph):
        assert sample_graph.recommend_courses("不存在的专业") == []


@pytest.fixture
def global_sample_graph(monkeypatch):
    """把示例图谱挂到模块全局实例（便捷函数读取的是模块级变量）。"""
    import app.knowledge_graph as kg_module

    graph = KnowledgeGraph.with_sample_data()
    monkeypatch.setattr(kg_module, "knowledge_graph", graph)
    return graph


class TestConvenienceFunctions:
    def test_get_major_info(self, global_sample_graph):
        assert get_major_info("人工智能")["college"] == "计算机学院"

    def test_compare_majors(self, global_sample_graph):
        result = compare_majors("人工智能", "软件工程")
        assert result["comparison"]["same_college"] is True

    def test_recommend_courses(self, global_sample_graph):
        recommended = recommend_courses("人工智能")
        assert [c["name"] for c in recommended] == ["深度学习"]

    def test_get_course_prerequisites(self, global_sample_graph):
        assert set(get_course_prerequisites("机器学习")) == {"数据结构", "深度学习"}
