"""app/knowledge_graph/__init__.py 内存知识图谱模块确定性单测。"""

from app.knowledge_graph import (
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


class TestEnums:
    def test_entity_types(self):
        assert EntityType.COLLEGE == "college"
        assert EntityType.MAJOR == "major"
        assert EntityType.COURSE == "course"
        assert EntityType.DEGREE == "degree"
        assert EntityType.POLICY == "policy"

    def test_relation_types(self):
        assert RelationType.BELONGS_TO == "belongs_to"
        assert RelationType.CONTAINS == "contains"
        assert RelationType.REQUIRES == "requires"
        assert RelationType.PREREQUISITE == "prerequisite"
        assert RelationType.RELATES_TO == "relates_to"


class TestDataclasses:
    def test_entity_default_properties(self):
        e = Entity("e1", EntityType.MAJOR, "人工智能")
        assert e.properties == {}

    def test_relation_default_properties(self):
        r = Relation("a", "b", RelationType.CONTAINS)
        assert r.properties == {}


class TestKnowledgeGraph:
    def test_init_sample_data(self):
        kg = KnowledgeGraph()
        assert len(kg.entities) == 8  # 2 学院 + 3 专业 + 3 课程
        assert len(kg.relations) == 8

    def test_get_entity(self):
        kg = KnowledgeGraph()
        assert kg.get_entity("major_ai").name == "人工智能"
        assert kg.get_entity("not_exists") is None

    def test_add_relation(self):
        kg = KnowledgeGraph()
        r = Relation("major_ai", "major_cs", RelationType.RELATES_TO)
        kg.add_relation(r)
        assert kg.relations[-1] is r

    def test_find_entities_by_name(self):
        kg = KnowledgeGraph()
        found = kg.find_entities_by_name("人工")
        assert len(found) == 1
        assert found[0].id == "major_ai"
        assert kg.find_entities_by_name("不存在的专业") == []

    def test_get_related_outgoing(self):
        kg = KnowledgeGraph()
        related = kg.get_related_entities("major_ai")
        assert len(related) == 3  # BELONGS_TO 学院 + CONTAINS 课程 x2
        names = {r["entity"].name for r in related}
        assert names == {"计算机学院", "机器学习", "深度学习"}

    def test_get_related_outgoing_filtered(self):
        kg = KnowledgeGraph()
        related = kg.get_related_entities("major_ai", RelationType.CONTAINS)
        assert len(related) == 2
        assert all(r["relation"] == "contains" for r in related)

    def test_get_related_incoming(self):
        kg = KnowledgeGraph()
        related = kg.get_related_entities("college_cs")
        assert len(related) == 3
        assert all(r["relation"] == "inverse_belongs_to" for r in related)

    def test_get_related_incoming_filtered(self):
        kg = KnowledgeGraph()
        related = kg.get_related_entities("college_cs", RelationType.BELONGS_TO)
        assert len(related) == 3

    def test_get_related_skips_missing_entity(self):
        kg = KnowledgeGraph()
        kg.add_relation(Relation("major_ai", "ghost", RelationType.RELATES_TO))
        related = kg.get_related_entities("major_ai")
        assert len(related) == 3  # ghost 实体不存在被跳过

    def test_get_major_info(self):
        kg = KnowledgeGraph()
        info = kg.get_major_info("人工智能")
        assert info["name"] == "人工智能"
        assert info["college"] == "计算机学院"
        assert len(info["courses"]) == 2
        assert info["courses"][0]["credits"] == 3

    def test_get_major_info_not_found(self):
        kg = KnowledgeGraph()
        assert "error" in kg.get_major_info("不存在")

    def test_get_major_info_without_college(self):
        kg = KnowledgeGraph()
        kg.add_entity(Entity("major_new", EntityType.MAJOR, "新专业", {}))
        info = kg.get_major_info("新专业")
        assert info["college"] is None
        assert info["courses"] == []

    def test_get_course_prerequisites(self):
        kg = KnowledgeGraph()
        prereqs = kg.get_course_prerequisites("机器学习")
        assert set(prereqs) == {"数据结构", "深度学习"}

    def test_get_course_prerequisites_not_found(self):
        kg = KnowledgeGraph()
        assert kg.get_course_prerequisites("不存在的课") == []

    def test_compare_majors(self):
        kg = KnowledgeGraph()
        result = kg.compare_majors("人工智能", "软件工程")
        assert result["comparison"]["same_college"] is True
        assert result["comparison"]["credit_diff"] == 0

    def test_compare_majors_error(self):
        kg = KnowledgeGraph()
        assert kg.compare_majors("人工智能", "不存在") == {"error": "专业信息不完整"}

    def test_recommend_courses(self):
        kg = KnowledgeGraph()
        recommended = kg.recommend_courses("人工智能")
        assert [c["name"] for c in recommended] == ["深度学习"]
        assert recommended[0]["semester"] == "7"

    def test_recommend_courses_with_interests(self):
        kg = KnowledgeGraph()
        recommended = kg.recommend_courses("人工智能", interests=["深度"])
        assert len(recommended) == 1
        assert recommended[0]["name"] == "深度学习"

    def test_recommend_courses_with_interests_no_match(self):
        kg = KnowledgeGraph()
        assert kg.recommend_courses("人工智能", interests=["量子"]) == []

    def test_recommend_courses_not_found(self):
        kg = KnowledgeGraph()
        assert kg.recommend_courses("不存在的专业") == []


class TestConvenienceFunctions:
    def test_get_major_info(self):
        assert get_major_info("人工智能")["college"] == "计算机学院"

    def test_compare_majors(self):
        result = compare_majors("人工智能", "软件工程")
        assert result["comparison"]["same_college"] is True

    def test_recommend_courses(self):
        recommended = recommend_courses("人工智能")
        assert [c["name"] for c in recommended] == ["深度学习"]

    def test_get_course_prerequisites(self):
        assert set(get_course_prerequisites("机器学习")) == {"数据结构", "深度学习"}

    def test_global_instance(self):
        assert isinstance(knowledge_graph, KnowledgeGraph)
