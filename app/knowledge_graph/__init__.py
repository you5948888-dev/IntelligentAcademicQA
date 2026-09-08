"""
知识图谱模块

功能：
1. 实体定义（专业、课程、学院等）
2. 关系定义（包含、先修、属于等）
3. 图谱查询
4. 推荐功能
"""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Dict, List


class EntityType(StrEnum):
    """实体类型"""

    COLLEGE = "college"  # 学院
    MAJOR = "major"  # 专业
    COURSE = "course"  # 课程
    DEGREE = "degree"  # 学位
    POLICY = "policy"  # 政策


class RelationType(StrEnum):
    """关系类型"""

    BELONGS_TO = "belongs_to"  # 属于
    CONTAINS = "contains"  # 包含
    REQUIRES = "requires"  # 要求
    PREREQUISITE = "prerequisite"  # 先修
    RELATES_TO = "relates_to"  # 相关


@dataclass
class Entity:
    """实体"""

    id: str
    type: EntityType
    name: str
    properties: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Relation:
    """关系"""

    source_id: str
    target_id: str
    type: RelationType
    properties: Dict[str, Any] = field(default_factory=dict)


class KnowledgeGraph:
    """知识图谱"""

    def __init__(self):
        self.entities: Dict[str, Entity] = {}
        self.relations: List[Relation] = []
        self._init_sample_data()

    def _init_sample_data(self):
        """初始化示例数据"""
        # 学院
        self.add_entity(
            Entity(
                id="college_cs",
                type=EntityType.COLLEGE,
                name="计算机学院",
                properties={"description": "计算机与信息工程学院"},
            )
        )

        self.add_entity(
            Entity(
                id="college_water",
                type=EntityType.COLLEGE,
                name="水利学院",
                properties={"description": "水利与土木工程学院"},
            )
        )

        # 专业
        self.add_entity(
            Entity(
                id="major_ai",
                type=EntityType.MAJOR,
                name="人工智能",
                properties={
                    "level": "undergraduate",
                    "duration": 4,
                    "required_credits": 160,
                },
            )
        )

        self.add_entity(
            Entity(
                id="major_cs",
                type=EntityType.MAJOR,
                name="计算机科学与技术",
                properties={
                    "level": "undergraduate",
                    "duration": 4,
                    "required_credits": 160,
                },
            )
        )

        self.add_entity(
            Entity(
                id="major_se",
                type=EntityType.MAJOR,
                name="软件工程",
                properties={
                    "level": "undergraduate",
                    "duration": 4,
                    "required_credits": 160,
                },
            )
        )

        # 课程
        self.add_entity(
            Entity(
                id="course_ml",
                type=EntityType.COURSE,
                name="机器学习",
                properties={
                    "credits": 3,
                    "type": "required",
                    "semester": "6",
                },
            )
        )

        self.add_entity(
            Entity(
                id="course_dl",
                type=EntityType.COURSE,
                name="深度学习",
                properties={
                    "credits": 3,
                    "type": "elective",
                    "semester": "7",
                },
            )
        )

        self.add_entity(
            Entity(
                id="course_ds",
                type=EntityType.COURSE,
                name="数据结构",
                properties={
                    "credits": 4,
                    "type": "required",
                    "semester": "3",
                },
            )
        )

        # 关系
        self.add_relation(Relation("major_ai", "college_cs", RelationType.BELONGS_TO))
        self.add_relation(Relation("major_cs", "college_cs", RelationType.BELONGS_TO))
        self.add_relation(Relation("major_se", "college_cs", RelationType.BELONGS_TO))

        self.add_relation(Relation("major_ai", "course_ml", RelationType.CONTAINS))
        self.add_relation(Relation("major_ai", "course_dl", RelationType.CONTAINS))
        self.add_relation(Relation("major_cs", "course_ds", RelationType.CONTAINS))

        self.add_relation(Relation("course_dl", "course_ml", RelationType.PREREQUISITE))
        self.add_relation(Relation("course_ml", "course_ds", RelationType.PREREQUISITE))

    def add_entity(self, entity: Entity):
        """添加实体"""
        self.entities[entity.id] = entity

    def add_relation(self, relation: Relation):
        """添加关系"""
        self.relations.append(relation)

    def get_entity(self, entity_id: str) -> Entity | None:
        """获取实体"""
        return self.entities.get(entity_id)

    def find_entities_by_name(self, name: str) -> List[Entity]:
        """根据名称查找实体"""
        return [entity for entity in self.entities.values() if name in entity.name]

    def get_related_entities(
        self,
        entity_id: str,
        relation_type: RelationType | None = None,
    ) -> List[Dict[str, Any]]:
        """获取相关实体"""
        related = []

        for relation in self.relations:
            if relation.source_id == entity_id:
                if relation_type is None or relation.type == relation_type:
                    target = self.entities.get(relation.target_id)
                    if target:
                        related.append(
                            {
                                "entity": target,
                                "relation": relation.type.value,
                                "properties": relation.properties,
                            }
                        )

            if relation.target_id == entity_id:
                if relation_type is None or relation.type == relation_type:
                    source = self.entities.get(relation.source_id)
                    if source:
                        related.append(
                            {
                                "entity": source,
                                "relation": f"inverse_{relation.type.value}",
                                "properties": relation.properties,
                            }
                        )

        return related

    def get_major_info(self, major_name: str) -> Dict[str, Any]:
        """获取专业信息"""
        entities = self.find_entities_by_name(major_name)

        if not entities:
            return {"error": f"未找到专业: {major_name}"}

        major = entities[0]

        # 获取所属学院
        colleges = self.get_related_entities(major.id, RelationType.BELONGS_TO)

        # 获取包含的课程
        courses = self.get_related_entities(major.id, RelationType.CONTAINS)

        return {
            "name": major.name,
            "properties": major.properties,
            "college": colleges[0]["entity"].name if colleges else None,
            "courses": [
                {
                    "name": c["entity"].name,
                    "credits": c["entity"].properties.get("credits"),
                    "type": c["entity"].properties.get("type"),
                }
                for c in courses
            ],
        }

    def get_course_prerequisites(self, course_name: str) -> List[str]:
        """获取课程先修要求"""
        entities = self.find_entities_by_name(course_name)

        if not entities:
            return []

        course = entities[0]
        prerequisites = self.get_related_entities(course.id, RelationType.PREREQUISITE)

        return [p["entity"].name for p in prerequisites]

    def compare_majors(self, major1: str, major2: str) -> Dict[str, Any]:
        """对比两个专业"""
        info1 = self.get_major_info(major1)
        info2 = self.get_major_info(major2)

        if "error" in info1 or "error" in info2:
            return {"error": "专业信息不完整"}

        return {
            "major1": info1,
            "major2": info2,
            "comparison": {
                "same_college": info1.get("college") == info2.get("college"),
                "credit_diff": info1["properties"].get("required_credits", 0)
                - info2["properties"].get("required_credits", 0),
            },
        }

    def recommend_courses(
        self, major_name: str, interests: List[str] = None
    ) -> List[Dict[str, Any]]:
        """推荐课程"""
        entities = self.find_entities_by_name(major_name)

        if not entities:
            return []

        major = entities[0]
        courses = self.get_related_entities(major.id, RelationType.CONTAINS)

        # 过滤选修课
        elective_courses = [c for c in courses if c["entity"].properties.get("type") == "elective"]

        # 如果有興趣关键词，进行匹配
        if interests:
            recommended = []
            for course in elective_courses:
                for interest in interests:
                    if interest in course["entity"].name:
                        recommended.append(course)
                        break
            return [
                {
                    "name": c["entity"].name,
                    "credits": c["entity"].properties.get("credits"),
                    "semester": c["entity"].properties.get("semester"),
                }
                for c in recommended
            ]

        return [
            {
                "name": c["entity"].name,
                "credits": c["entity"].properties.get("credits"),
                "semester": c["entity"].properties.get("semester"),
            }
            for c in elective_courses
        ]


# 全局实例
knowledge_graph = KnowledgeGraph()


# 便捷函数
def get_major_info(major_name: str) -> Dict[str, Any]:
    """获取专业信息"""
    return knowledge_graph.get_major_info(major_name)


def compare_majors(major1: str, major2: str) -> Dict[str, Any]:
    """对比专业"""
    return knowledge_graph.compare_majors(major1, major2)


def recommend_courses(major_name: str, interests: List[str] = None) -> List[Dict[str, Any]]:
    """推荐课程"""
    return knowledge_graph.recommend_courses(major_name, interests)


def get_course_prerequisites(course_name: str) -> List[str]:
    """获取先修课程"""
    return knowledge_graph.get_course_prerequisites(course_name)
