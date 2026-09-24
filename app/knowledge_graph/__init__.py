"""知识图谱模块。

图谱**不内置示例数据**：真实节点与关系由 `KnowledgeGraph.build_from_documents()`
依据知识库文档元数据（college / major / doc_type）构建，保证「图里有的，知识库里
一定有」。演示或测试需要固定数据时，显式调用 `KnowledgeGraph.with_sample_data()`。

功能：
1. 实体定义（学院、专业、文档类型、文档、课程等）
2. 关系定义（属于、包含、先修、相关等）
3. 语料建图与图谱查询（概览 / 检索 / 邻居子图）
4. 专业、课程查询与推荐
"""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Dict, Iterable, List, Mapping


class EntityType(StrEnum):
    """实体类型"""

    COLLEGE = "college"  # 学院
    MAJOR = "major"  # 专业
    COURSE = "course"  # 课程
    DEGREE = "degree"  # 学位
    POLICY = "policy"  # 政策
    DOCUMENT = "document"  # 知识库文档
    DOC_TYPE = "doc_type"  # 文档类型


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


# 文档类型中文名（与知识库 API 的 doc-types 字典保持一致，用于生成可读节点名）。
DOC_TYPE_LABELS: Dict[str, str] = {
    "training_plan": "培养方案",
    "student_handbook": "学生手册",
    "course_outline": "课程大纲",
    "notice": "通知公告",
    "policy": "政策文件",
    "faq": "常见问题",
    "other": "其他",
}


def _college_node_id(name: str) -> str:
    return f"college::{name}"


def _major_node_id(name: str) -> str:
    return f"major::{name}"


def _doc_type_node_id(value: str) -> str:
    return f"doc_type::{value}"


def _document_node_id(doc_id: Any) -> str:
    return f"document::{doc_id}"


class KnowledgeGraph:
    """知识图谱（进程内内存图）。

    使用示例：
        graph = KnowledgeGraph()
        graph.build_from_documents(records)

        graph.overview()
        graph.get_major_info("人工智能")
    """

    def __init__(self, documents: Iterable[Mapping[str, Any]] | None = None):
        self.entities: Dict[str, Entity] = {}
        self.relations: List[Relation] = []

        if documents is not None:
            self.build_from_documents(documents)

    # ============================================================
    # 建图
    # ============================================================

    def clear(self) -> None:
        """清空图谱。"""
        self.entities.clear()
        self.relations.clear()

    def build_from_documents(self, records: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
        """依据知识库文档记录重建图谱，返回最新概览。

        records 每项支持以下键：
        - doc_id / source_file（或 filename）：生成文档节点
        - doc_type / college / major：生成分类节点与关系

        来源是知识库文档表这一唯一事实源，因此不会出现「图里有、库里没有」的数据。
        """
        self.clear()

        for record in records:
            doc_id = record.get("doc_id")
            source_file = str(record.get("source_file") or record.get("filename") or "").strip()
            if doc_id is None or not source_file:
                continue

            document_id = _document_node_id(doc_id)
            doc_type = str(record.get("doc_type") or "other")
            self.add_entity(
                Entity(
                    id=document_id,
                    type=EntityType.DOCUMENT,
                    name=source_file,
                    properties={
                        "doc_id": doc_id,
                        "doc_type": doc_type,
                        "student_level": record.get("student_level"),
                        "chunk_count": int(record.get("chunk_count") or 0),
                        "status": record.get("status"),
                    },
                )
            )

            # 文档 -> 文档类型
            doc_type_id = _doc_type_node_id(doc_type)
            self._ensure_category_node(
                doc_type_id,
                EntityType.DOC_TYPE,
                DOC_TYPE_LABELS.get(doc_type, doc_type),
                {"value": doc_type},
            )
            self.add_relation(Relation(document_id, doc_type_id, RelationType.BELONGS_TO))

            college = str(record.get("college") or "").strip()
            if college:
                college_id = _college_node_id(college)
                self._ensure_category_node(college_id, EntityType.COLLEGE, college)
                self.add_relation(Relation(document_id, college_id, RelationType.RELATES_TO))

            major = str(record.get("major") or "").strip()
            if major:
                major_id = _major_node_id(major)
                self._ensure_category_node(major_id, EntityType.MAJOR, major)
                self.add_relation(Relation(document_id, major_id, RelationType.RELATES_TO))

                # 专业 -> 学院（同一对只连一条）
                if college:
                    belongs = Relation(major_id, _college_node_id(college), RelationType.BELONGS_TO)
                    if belongs not in self.relations:
                        self.add_relation(belongs)

        return self.overview()

    def _ensure_category_node(
        self,
        entity_id: str,
        entity_type: EntityType,
        name: str,
        properties: Dict[str, Any] | None = None,
    ) -> None:
        """确保分类节点存在，并累加其文档数量。"""
        entity = self.entities.get(entity_id)
        if entity is None:
            entity = Entity(
                id=entity_id, type=entity_type, name=name, properties=dict(properties or {})
            )
            entity.properties["document_count"] = 0
            self.add_entity(entity)

        entity.properties["document_count"] = int(entity.properties.get("document_count") or 0) + 1

    @classmethod
    def with_sample_data(cls) -> "KnowledgeGraph":
        """构造仅用于演示/测试的最小图谱（真实图谱请用 build_from_documents）。"""
        graph = cls()

        graph.add_entity(
            Entity(
                id="college_cs",
                type=EntityType.COLLEGE,
                name="计算机学院",
                properties={"description": "计算机与信息工程学院"},
            )
        )
        graph.add_entity(
            Entity(
                id="college_water",
                type=EntityType.COLLEGE,
                name="水利学院",
                properties={"description": "水利与土木工程学院"},
            )
        )

        for major_id, major_name in (
            ("major_ai", "人工智能"),
            ("major_cs", "计算机科学与技术"),
            ("major_se", "软件工程"),
        ):
            graph.add_entity(
                Entity(
                    id=major_id,
                    type=EntityType.MAJOR,
                    name=major_name,
                    properties={"level": "undergraduate", "duration": 4, "required_credits": 160},
                )
            )

        for course_id, course_name, credits, course_type, semester in (
            ("course_ml", "机器学习", 3, "required", "6"),
            ("course_dl", "深度学习", 3, "elective", "7"),
            ("course_ds", "数据结构", 4, "required", "3"),
        ):
            graph.add_entity(
                Entity(
                    id=course_id,
                    type=EntityType.COURSE,
                    name=course_name,
                    properties={"credits": credits, "type": course_type, "semester": semester},
                )
            )

        graph.add_relation(Relation("major_ai", "college_cs", RelationType.BELONGS_TO))
        graph.add_relation(Relation("major_cs", "college_cs", RelationType.BELONGS_TO))
        graph.add_relation(Relation("major_se", "college_cs", RelationType.BELONGS_TO))

        graph.add_relation(Relation("major_ai", "course_ml", RelationType.CONTAINS))
        graph.add_relation(Relation("major_ai", "course_dl", RelationType.CONTAINS))
        graph.add_relation(Relation("major_cs", "course_ds", RelationType.CONTAINS))

        graph.add_relation(Relation("course_dl", "course_ml", RelationType.PREREQUISITE))
        graph.add_relation(Relation("course_ml", "course_ds", RelationType.PREREQUISITE))

        return graph

    # ============================================================
    # 基础读写
    # ============================================================

    def add_entity(self, entity: Entity) -> None:
        """添加实体"""
        self.entities[entity.id] = entity

    def add_relation(self, relation: Relation) -> None:
        """添加关系"""
        self.relations.append(relation)

    def get_entity(self, entity_id: str) -> Entity | None:
        """获取实体"""
        return self.entities.get(entity_id)

    def find_entities_by_name(self, name: str) -> List[Entity]:
        """根据名称查找实体"""
        return [entity for entity in self.entities.values() if name in entity.name]

    def find_entities_by_type(self, name: str, entity_type: EntityType) -> List[Entity]:
        """按类型 + 名称查找实体（避免文档节点干扰专业/课程查询）。"""
        return [entity for entity in self.find_entities_by_name(name) if entity.type == entity_type]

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

    # ============================================================
    # 图谱查询（概览 / 检索 / 邻居）
    # ============================================================

    def overview(self) -> Dict[str, Any]:
        """图谱概览：各类型节点数、各类型关系数与总量。"""
        node_counts: Dict[str, int] = {}
        for entity in self.entities.values():
            node_counts[entity.type.value] = node_counts.get(entity.type.value, 0) + 1

        relation_counts: Dict[str, int] = {}
        for relation in self.relations:
            relation_counts[relation.type.value] = relation_counts.get(relation.type.value, 0) + 1

        return {
            "node_counts": node_counts,
            "relation_counts": relation_counts,
            "total_nodes": len(self.entities),
            "total_relations": len(self.relations),
        }

    def search_nodes(
        self,
        keyword: str = "",
        node_type: str | None = None,
        limit: int = 20,
    ) -> List[Entity]:
        """按关键词与节点类型检索节点（按类型 + 名称排序，结果稳定）。"""
        matched = [
            entity
            for entity in self.entities.values()
            if (not node_type or entity.type.value == node_type)
            and (not keyword or keyword in entity.name)
        ]
        matched.sort(key=lambda entity: (entity.type.value, entity.name))
        return matched[: max(1, limit)]

    def get_neighbors(self, entity_id: str, depth: int = 1) -> Dict[str, Any]:
        """返回以某节点为中心的邻居子图（最多 depth 层）。"""
        if entity_id not in self.entities:
            return {"root": entity_id, "nodes": [], "edges": []}

        visited = {entity_id}
        frontier = [entity_id]
        edges: List[Dict[str, str]] = []
        seen_edges = set()

        for _ in range(max(1, depth)):
            next_frontier: List[str] = []
            for current in frontier:
                for relation in self.relations:
                    if relation.source_id == current:
                        other = relation.target_id
                    elif relation.target_id == current:
                        other = relation.source_id
                    else:
                        continue

                    if other not in self.entities:
                        continue

                    edge_key = (relation.source_id, relation.target_id, relation.type.value)
                    if edge_key not in seen_edges:
                        seen_edges.add(edge_key)
                        edges.append(
                            {
                                "source": relation.source_id,
                                "target": relation.target_id,
                                "type": relation.type.value,
                            }
                        )

                    if other not in visited:
                        visited.add(other)
                        next_frontier.append(other)

            frontier = next_frontier
            if not frontier:
                break

        nodes = [
            {
                "id": node_id,
                "name": self.entities[node_id].name,
                "type": self.entities[node_id].type.value,
                "properties": self.entities[node_id].properties,
            }
            for node_id in sorted(visited)
        ]

        return {"root": entity_id, "nodes": nodes, "edges": edges}

    # ============================================================
    # 专业 / 课程查询
    # ============================================================

    def get_major_info(self, major_name: str) -> Dict[str, Any]:
        """获取专业信息"""
        entities = self.find_entities_by_type(major_name, EntityType.MAJOR)

        if not entities:
            return {"error": f"未找到专业: {major_name}"}

        major = entities[0]

        # 获取所属学院
        colleges = self.get_related_entities(major.id, RelationType.BELONGS_TO)

        # 获取包含的课程
        courses = self.get_related_entities(major.id, RelationType.CONTAINS)

        return {
            "id": major.id,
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
        entities = self.find_entities_by_type(course_name, EntityType.COURSE)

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
        entities = self.find_entities_by_type(major_name, EntityType.MAJOR)

        if not entities:
            return []

        major = entities[0]
        courses = self.get_related_entities(major.id, RelationType.CONTAINS)

        # 过滤选修课
        elective_courses = [c for c in courses if c["entity"].properties.get("type") == "elective"]

        # 如果有兴趣关键词，进行匹配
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


# 全局实例：导入时不读库、不建图，保持零副作用；真实语料图谱由
# `KnowledgeGraphService.rebuild_from_corpus()` 在应用启动与知识库变更后填充。
knowledge_graph = KnowledgeGraph()


def get_default_graph() -> KnowledgeGraph:
    """获取全局知识图谱实例。"""
    return knowledge_graph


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
