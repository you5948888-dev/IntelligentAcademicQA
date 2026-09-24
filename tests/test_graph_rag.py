"""app/knowledge_graph/graph_rag.py GraphRAG 模块确定性单测。"""

from app.knowledge_graph.graph_rag import (
    Entity,
    EntityExtractor,
    GraphBuilder,
    GraphRAGEngine,
    Relation,
    RelationExtractor,
    build_graph_from_document,
)


class TestDataclasses:
    def test_entity_defaults(self):
        e = Entity(name="人工智能专业", type="major")
        assert e.name == "人工智能专业"
        assert e.type == "major"
        assert e.properties is None

    def test_relation_default_weight(self):
        r = Relation(source="a", target="b", type="CONTAINS")
        assert r.weight == 1.0
        assert r.source == "a"
        assert r.target == "b"


class TestEntityExtractor:
    def test_major_pattern(self):
        assert EntityExtractor.extract("人工智能专业") == [Entity("人工智能专业", "major")]

    def test_course_pattern(self):
        assert EntityExtractor.extract("数据结构课") == [Entity("数据结构课", "course")]

    def test_college_pattern(self):
        entities = EntityExtractor.extract("计算机学院")
        names = {e.name: e.type for e in entities}
        assert names["计算机学院"] == "college"
        # "学院" 结尾文本同时会命中 course 的 "学" 模式
        assert names["计算机学"] == "course"

    def test_concept_keywords(self):
        entities = EntityExtractor.extract("修满学分、绩点达标、顺利毕业、获得学位")
        concepts = {e.name for e in entities if e.type == "concept"}
        assert concepts == {"学分", "绩点", "毕业", "学位"}

    def test_extract_from_combined_text(self):
        text = "人工智能专业属于计算机学院，数据结构课需要数据库课，需要160学分。"
        entities = EntityExtractor.extract(text)
        by_type = {}
        for e in entities:
            by_type.setdefault(e.type, set()).add(e.name)
        assert "人工智能专业" in by_type["major"]
        assert "人工智能专业属于计算机学院" in by_type["college"]
        assert "学分" in by_type["concept"]
        assert "数据结构课需要数据库课" in by_type["course"]

    def test_deduplicates_duplicate_matches(self):
        assert EntityExtractor.extract("人工智能专业。人工智能专业。") == [
            Entity("人工智能专业", "major")
        ]

    def test_empty_text(self):
        assert EntityExtractor.extract("") == []


class TestRelationExtractor:
    def test_belongs_to(self):
        relations = RelationExtractor.extract("人工智能专业属于计算机学院。")
        assert [(r.type, r.source, r.target) for r in relations] == [
            ("BELONGS_TO", "人工智能专业", "计算机学院")
        ]

    def test_prerequisite_via_xuyao(self):
        relations = RelationExtractor.extract("数据结构课需要数据库课。")
        assert [(r.type, r.source, r.target) for r in relations] == [
            ("PREREQUISITE", "数据结构课", "数据库课")
        ]

    def test_prerequisite_via_xianxiu(self):
        relations = RelationExtractor.extract("数据结构课先修离散数学课")
        assert any(
            r.type == "PREREQUISITE" and r.source == "数据结构课" and r.target == "离散数学课"
            for r in relations
        )

    def test_all_relation_types(self):
        text = "人工智能专业属于计算机学院。数据结构课需要数据库课。人工智能专业要求160学分。"
        relations = RelationExtractor.extract(text)
        assert [(r.type, r.source, r.target) for r in relations] == [
            ("BELONGS_TO", "人工智能专业", "计算机学院"),
            ("CONTAINS", "人工智能专业属于计算机学院", "人工智能专业"),
            ("CONTAINS", "人工智能专业", "数据结构课需要数据库课"),
            ("PREREQUISITE", "数据结构课", "数据库课"),
            ("REQUIRES", "人工智能专业属于计算机学院", "160学分"),
        ]

    def test_empty_text(self):
        assert RelationExtractor.extract("") == []


class TestGraphBuilder:
    def test_build_from_text_filters_unknown_targets(self):
        text = "人工智能专业属于计算机学院。数据结构课需要数据库课。人工智能专业要求160学分。"
        result = GraphBuilder().build_from_text(text)
        assert len(result.entities) == 5
        assert [(r.type, r.source, r.target) for r in result.relations] == [
            ("CONTAINS", "人工智能专业属于计算机学院", "人工智能专业"),
            ("CONTAINS", "人工智能专业", "数据结构课需要数据库课"),
        ]
        # REQUIRES/BELONGS_TO/PREREQUISITE 的端点不在实体集合中，被过滤
        assert all(r.type == "CONTAINS" for r in result.relations)

    def test_build_from_document_merges_paragraphs(self):
        content = "人工智能专业属于计算机学院。数据结构课需要数据库课。\n\n人工智能专业。"
        result = GraphBuilder().build_from_document(content)
        assert len(result.entities) == 4
        assert [(r.type, r.source, r.target) for r in result.relations] == [
            ("CONTAINS", "人工智能专业", "数据结构课需要数据库课")
        ]

    def test_build_from_document_deduplicates_across_paragraphs(self):
        result = GraphBuilder().build_from_document("人工智能专业。\n\n人工智能专业。")
        assert len(result.entities) == 1
        assert result.entities[0].name == "人工智能专业"

    def test_build_from_document_with_metadata(self):
        result = GraphBuilder().build_from_document("人工智能专业属于计算机学院。", {"doc": "x"})
        assert len(result.entities) == 3
        assert len(result.relations) == 0

    def test_deduplicate_entities(self):
        entities = [
            Entity("A", "major"),
            Entity("A", "major"),
            Entity("A", "college"),
            Entity("B", "major"),
        ]
        unique = GraphBuilder()._deduplicate_entities(entities)
        assert len(unique) == 3

    def test_deduplicate_relations(self):
        relations = [
            Relation("A", "B", "X", 1.0),
            Relation("A", "B", "X", 2.0),
            Relation("A", "C", "Y"),
        ]
        unique = GraphBuilder()._deduplicate_relations(relations)
        assert len(unique) == 2

    def test_filter_relations(self):
        entities = [Entity("A", "major"), Entity("C", "college")]
        relations = [
            Relation("A", "B", "X"),
            Relation("A", "C", "Y"),
        ]
        kept = GraphBuilder()._filter_relations(relations, entities)
        assert kept == [Relation("A", "C", "Y")]


class FakeKnowledgeGraph:
    def __init__(self):
        self.entities = []
        self.relations = []

    def add_entity(self, entity):
        self.entities.append(entity)

    def add_relation(self, relation):
        self.relations.append(relation)


class TestGraphRAGEngine:
    def test_init(self):
        engine = GraphRAGEngine(vectorstore="vs", knowledge_graph="kg")
        assert engine.vectorstore == "vs"
        assert engine.knowledge_graph == "kg"
        assert isinstance(engine.graph_builder, GraphBuilder)

    def test_index_document_stores_to_graph(self):
        kg = FakeKnowledgeGraph()
        engine = GraphRAGEngine(knowledge_graph=kg)
        result = engine.index_document(
            "人工智能专业属于计算机学院。数据结构课需要数据库课。人工智能专业要求160学分。"
        )
        assert len(result.entities) == 5
        assert len(result.relations) == 2
        assert len(kg.entities) == 5
        assert len(kg.relations) == 2

    def test_index_document_without_graph(self):
        engine = GraphRAGEngine()
        result = engine.index_document("人工智能专业属于计算机学院。")
        assert len(result.entities) == 3

    def test_analyze_question_kg_only(self):
        analysis = GraphRAGEngine()._analyze_question("计算机学院有哪些专业")
        assert analysis["use_kg"] is True
        assert analysis["use_rag"] is False

    def test_analyze_question_rag_only(self):
        analysis = GraphRAGEngine()._analyze_question("如何申请奖学金")
        assert analysis["use_kg"] is False
        assert analysis["use_rag"] is True

    def test_analyze_question_both(self):
        analysis = GraphRAGEngine()._analyze_question("先修课程要求")
        assert analysis["use_kg"] is True
        assert analysis["use_rag"] is True
        assert "entities" in analysis

    def test_extract_entities(self):
        engine = GraphRAGEngine()
        found = engine._extract_entities("人工智能专业，计算机学院，数据结构课")
        assert found == ["人工智能专业", "计算机学院", "数据结构课"]

    def test_query_with_kg(self):
        class FakeKG:
            def __init__(self):
                self.calls = []

            def get_major_info(self, name):
                self.calls.append(name)
                if name == "人工智能专业":
                    return {"name": "人工智能专业", "college": "计算机学院"}
                return {"error": "未找到"}

        kg = FakeKG()
        result = GraphRAGEngine(knowledge_graph=kg).query("人工智能专业有哪些课程")
        assert result["kg_results"] == [{"name": "人工智能专业", "college": "计算机学院"}]
        assert result["rag_results"] == []
        assert result["analysis"]["use_kg"] is True
        assert set(kg.calls) == {"人工智能专业", "人工智能专业有哪些课"}

    def test_query_skips_error_result(self):
        class FakeKG:
            def get_major_info(self, name):
                return {"error": "未找到专业"}

        result = GraphRAGEngine(knowledge_graph=FakeKG()).query("人工智能专业有哪些课程")
        assert result["kg_results"] == []

    def test_query_without_kg_trigger(self):
        class FakeKG:
            def get_major_info(self, name):
                raise AssertionError("不应查询知识图谱")

        result = GraphRAGEngine(knowledge_graph=FakeKG()).query("如何学习算法")
        assert result["kg_results"] == []

    def test_query_without_knowledge_graph(self):
        result = GraphRAGEngine().query("人工智能专业有哪些课程")
        assert result["kg_results"] == []
        assert result["rag_results"] == []

    def test_query_rag_always_empty(self):
        engine = GraphRAGEngine()
        assert engine._query_rag("问题", {"use_rag": True}) == []

    def test_merge_results(self):
        engine = GraphRAGEngine()
        result = engine._merge_results([{"a": 1}], [{"b": 2}], {"use_kg": True})
        assert result == {
            "kg_results": [{"a": 1}],
            "rag_results": [{"b": 2}],
            "analysis": {"use_kg": True},
        }


def test_build_graph_from_document():
    result = build_graph_from_document(
        "人工智能专业属于计算机学院。数据结构课需要数据库课。人工智能专业要求160学分。"
    )
    assert len(result.entities) == 5
    assert len(result.relations) == 2
