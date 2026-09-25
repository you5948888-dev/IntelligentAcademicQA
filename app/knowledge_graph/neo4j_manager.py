"""
Neo4j知识图谱模块（支持多项目隔离）

功能：
1. Neo4j连接管理
2. 实体和关系的CRUD
3. 项目数据隔离
4. 复杂图查询
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Dict, List, Optional

from ..core import get_logger

logger = get_logger(__name__)

# 项目标识（Neo4j 节点标签命名空间，用于多项目数据隔离）
PROJECT_NAME = "AcademicQA"


class EntityType(StrEnum):
    """实体类型"""

    COLLEGE = "College"
    MAJOR = "Major"
    COURSE = "Course"
    DEGREE = "Degree"
    POLICY = "Policy"


class RelationType(StrEnum):
    """关系类型"""

    BELONGS_TO = "BELONGS_TO"
    CONTAINS = "CONTAINS"
    REQUIRES = "REQUIRES"
    PREREQUISITE = "PREREQUISITE"
    RELATES_TO = "RELATES_TO"


@dataclass
class Entity:
    """实体"""

    id: str
    type: EntityType
    name: str
    properties: Dict[str, Any]


@dataclass
class Relation:
    """关系"""

    source_id: str
    target_id: str
    type: RelationType
    properties: Dict[str, Any]


class Neo4jManager:
    """Neo4j管理器（支持多项目）"""

    _instance: Optional["Neo4jManager"] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if hasattr(self, "_initialized"):
            return

        self._initialized = True
        self.driver = None
        self.logger = get_logger("neo4j")

    def connect(
        self,
        uri: str = "bolt://localhost:7687",
        user: str = "neo4j",
        password: str = "12345678",
    ):
        """连接Neo4j"""
        try:
            from neo4j import GraphDatabase

            self.driver = GraphDatabase.driver(uri, auth=(user, password))

            # 测试连接
            with self.driver.session() as session:
                session.run("RETURN 1")

            self.logger.info(f"Neo4j连接成功: {uri}")

        except ImportError:
            self.logger.warning("neo4j包未安装，请运行: pip install neo4j")
            raise
        except Exception as e:
            self.logger.error(f"Neo4j连接失败: {e}")
            raise

    def close(self):
        """关闭连接"""
        if self.driver:
            self.driver.close()
            self.logger.info("Neo4j连接关闭")

    def is_connected(self) -> bool:
        """检查连接状态"""
        if not self.driver:
            return False

        try:
            with self.driver.session() as session:
                session.run("RETURN 1")
            return True
        except Exception:
            return False

    # ============================================================
    # 实体操作（带项目隔离）
    # ============================================================

    def create_entity(self, entity: Entity, project: str = PROJECT_NAME) -> bool:
        """创建实体（带项目标签）"""
        try:
            with self.driver.session() as session:
                query = f"""
                MERGE (n:{project}:{entity.type.value} {{id: $id}})
                SET n.name = $name
                SET n += $properties
                RETURN n
                """
                session.run(
                    query,
                    id=entity.id,
                    name=entity.name,
                    properties=entity.properties,
                )

            self.logger.info(f"创建实体: {entity.name} ({entity.type.value})")
            return True

        except Exception as e:
            self.logger.error(f"创建实体失败: {e}")
            return False

    def get_entity(self, entity_id: str, project: str = PROJECT_NAME) -> Dict[str, Any] | None:
        """获取实体"""
        try:
            with self.driver.session() as session:
                query = f"""
                MATCH (n:{project} {{id: $id}})
                RETURN n, labels(n) AS labels
                """
                result = session.run(query, id=entity_id)
                record = result.single()

                if record:
                    node = record["n"]
                    return {
                        "id": node["id"],
                        "name": node["name"],
                        "type": record["labels"][0] if record["labels"] else "Unknown",
                        "properties": dict(node),
                    }
                return None

        except Exception as e:
            self.logger.error(f"获取实体失败: {e}")
            return None

    def find_entities_by_name(
        self, name: str, entity_type: str | None = None, project: str = PROJECT_NAME
    ) -> List[Dict[str, Any]]:
        """根据名称查找实体"""
        try:
            with self.driver.session() as session:
                if entity_type:
                    query = f"""
                    MATCH (n:{project}:{entity_type})
                    WHERE n.name CONTAINS $name
                    RETURN n, labels(n) AS labels
                    LIMIT 10
                    """
                else:
                    query = f"""
                    MATCH (n:{project})
                    WHERE n.name CONTAINS $name
                    RETURN n, labels(n) AS labels
                    LIMIT 10
                    """

                result = session.run(query, name=name)

                entities = []
                for record in result:
                    node = record["n"]
                    entities.append(
                        {
                            "id": node["id"],
                            "name": node["name"],
                            "type": record["labels"][0] if record["labels"] else "Unknown",
                            "properties": dict(node),
                        }
                    )

                return entities

        except Exception as e:
            self.logger.error(f"查找实体失败: {e}")
            return []

    # ============================================================
    # 关系操作（带项目隔离）
    # ============================================================

    def create_relation(self, relation: Relation, project: str = PROJECT_NAME) -> bool:
        """创建关系"""
        try:
            with self.driver.session() as session:
                query = f"""
                MATCH (a:{project} {{id: $source_id}})
                MATCH (b:{project} {{id: $target_id}})
                MERGE (a)-[r:{relation.type.value}]->(b)
                SET r += $properties
                RETURN r
                """
                session.run(
                    query,
                    source_id=relation.source_id,
                    target_id=relation.target_id,
                    properties=relation.properties,
                )

            self.logger.info(
                f"创建关系: {relation.source_id} -[{relation.type.value}]-> {relation.target_id}"
            )
            return True

        except Exception as e:
            self.logger.error(f"创建关系失败: {e}")
            return False

    def get_related_entities(
        self,
        entity_id: str,
        relation_type: str | None = None,
        direction: str = "outgoing",
        project: str = PROJECT_NAME,
    ) -> List[Dict[str, Any]]:
        """获取相关实体"""
        try:
            with self.driver.session() as session:
                if direction == "outgoing":
                    if relation_type:
                        query = f"""
                        MATCH (n:{project} {{id: $id}})-[r:{relation_type}]->(m:{project})
                        RETURN m, type(r) AS relation_type, r AS relation
                        """
                    else:
                        query = f"""
                        MATCH (n:{project} {{id: $id}})-[r]->(m:{project})
                        RETURN m, type(r) AS relation_type, r AS relation
                        """
                elif direction == "incoming":
                    if relation_type:
                        query = f"""
                        MATCH (m:{project})-[r:{relation_type}]->(n:{project} {{id: $id}})
                        RETURN m, type(r) AS relation_type, r AS relation
                        """
                    else:
                        query = f"""
                        MATCH (m:{project})-[r]->(n:{project} {{id: $id}})
                        RETURN m, type(r) AS relation_type, r AS relation
                        """
                else:  # both
                    if relation_type:
                        query = f"""
                        MATCH (n:{project} {{id: $id}})-[r:{relation_type}]-(m:{project})
                        RETURN m, type(r) AS relation_type, r AS relation
                        """
                    else:
                        query = f"""
                        MATCH (n:{project} {{id: $id}}-[r]-(m:{project})
                        RETURN m, type(r) AS relation_type, r AS relation
                        """

                result = session.run(query, id=entity_id)

                related = []
                for record in result:
                    node = record["m"]
                    related.append(
                        {
                            "id": node["id"],
                            "name": node["name"],
                            "relation_type": record["relation_type"],
                            "properties": dict(node),
                        }
                    )

                return related

        except Exception as e:
            self.logger.error(f"获取相关实体失败: {e}")
            return []

    # ============================================================
    # 高级查询
    # ============================================================

    def get_major_info(self, major_name: str, project: str = PROJECT_NAME) -> Dict[str, Any]:
        """获取专业完整信息"""
        try:
            with self.driver.session() as session:
                query = f"""
                MATCH (m:{project}:Major)-[:BELONGS_TO]->(c:{project}:College)
                WHERE m.name CONTAINS $name
                OPTIONAL MATCH (m)-[:CONTAINS]->(course:{project}:Course)
                RETURN m, c, collect(course) AS courses
                """
                result = session.run(query, name=major_name)
                record = result.single()

                if not record:
                    return {"error": f"未找到专业: {major_name}"}

                major = record["m"]
                college = record["c"]
                courses = record["courses"]

                return {
                    "name": major["name"],
                    "properties": dict(major),
                    "college": college["name"] if college else None,
                    "courses": [
                        {
                            "name": c["name"],
                            "credits": c.get("credits"),
                            "type": c.get("type"),
                            "semester": c.get("semester"),
                        }
                        for c in courses
                    ],
                }

        except Exception as e:
            self.logger.error(f"获取专业信息失败: {e}")
            return {"error": str(e)}

    def compare_majors(
        self, major1: str, major2: str, project: str = PROJECT_NAME
    ) -> Dict[str, Any]:
        """对比两个专业"""
        try:
            with self.driver.session() as session:
                query = f"""
                MATCH (m1:{project}:Major)-[:CONTAINS]->(c1:{project}:Course)
                WHERE m1.name CONTAINS $major1
                WITH m1, collect(c1) AS courses1
                MATCH (m2:{project}:Major)-[:CONTAINS]->(c2:{project}:Course)
                WHERE m2.name CONTAINS $major2
                RETURN m1, courses1, m2, collect(c2) AS courses2
                """
                result = session.run(query, major1=major1, major2=major2)
                record = result.single()

                if not record:
                    return {"error": "专业信息不完整"}

                m1 = record["m1"]
                m2 = record["m2"]
                courses1 = record["courses1"]
                courses2 = record["courses2"]

                course_names1 = {c["name"] for c in courses1}
                course_names2 = {c["name"] for c in courses2}
                common_courses = course_names1 & course_names2

                return {
                    "major1": {
                        "name": m1["name"],
                        "required_credits": m1.get("required_credits"),
                        "courses": [c["name"] for c in courses1],
                    },
                    "major2": {
                        "name": m2["name"],
                        "required_credits": m2.get("required_credits"),
                        "courses": [c["name"] for c in courses2],
                    },
                    "common_courses": list(common_courses),
                    "unique_to_major1": list(course_names1 - course_names2),
                    "unique_to_major2": list(course_names2 - course_names1),
                }

        except Exception as e:
            self.logger.error(f"对比专业失败: {e}")
            return {"error": str(e)}

    def get_course_path(
        self, start_course: str, end_course: str, project: str = PROJECT_NAME
    ) -> List[List[str]]:
        """获取课程学习路径"""
        try:
            with self.driver.session() as session:
                query = f"""
                MATCH path = (start:{project}:Course)-[:PREREQUISITE*..5]->(end:{project}:Course)
                WHERE start.name CONTAINS $start AND end.name CONTAINS $end
                RETURN [node IN nodes(path) | node.name] AS course_path
                LIMIT 5
                """
                result = session.run(query, start=start_course, end=end_course)

                paths = []
                for record in result:
                    paths.append(record["course_path"])

                return paths

        except Exception as e:
            self.logger.error(f"获取课程路径失败: {e}")
            return []

    def get_statistics(self, project: str = PROJECT_NAME) -> Dict[str, Any]:
        """获取图谱统计"""
        try:
            with self.driver.session() as session:
                # 统计各类型节点数量
                node_count_query = f"""
                MATCH (n:{project})
                RETURN labels(n) AS label, count(n) AS count
                """
                node_counts = {}
                for record in session.run(node_count_query):
                    label = record["label"][0] if record["label"] else "Unknown"
                    node_counts[label] = record["count"]

                # 统计关系数量
                relation_count_query = f"""
                MATCH (:{project})-[r]->(:{project})
                RETURN type(r) AS type, count(r) AS count
                """
                relation_counts = {}
                for record in session.run(relation_count_query):
                    relation_counts[record["type"]] = record["count"]

                return {
                    "node_counts": node_counts,
                    "relation_counts": relation_counts,
                    "total_nodes": sum(node_counts.values()),
                    "total_relations": sum(relation_counts.values()),
                }

        except Exception as e:
            self.logger.error(f"获取统计失败: {e}")
            return {"error": str(e)}

    def clear_project_data(self, project: str = PROJECT_NAME) -> bool:
        """清空项目数据"""
        try:
            with self.driver.session() as session:
                query = f"""
                MATCH (n:{project})
                DETACH DELETE n
                """
                session.run(query)

            self.logger.info(f"清空项目数据: {project}")
            return True

        except Exception as e:
            self.logger.error(f"清空项目数据失败: {e}")
            return False


# ============================================================
# 初始化函数
# ============================================================


def init_neo4j_with_sample_data(project: str = PROJECT_NAME):
    """初始化Neo4j并导入示例数据"""
    manager = Neo4jManager()

    try:
        manager.connect()
    except Exception as e:
        logger.warning(f"Neo4j连接失败，跳过初始化: {e}")
        return False

    # 清空项目数据
    manager.clear_project_data(project)

    # 创建学院
    colleges = [
        Entity("college_cs", EntityType.COLLEGE, "计算机学院", {}),
        Entity("college_water", EntityType.COLLEGE, "水利学院", {}),
        Entity("college_electric", EntityType.COLLEGE, "电气工程学院", {}),
    ]

    for college in colleges:
        manager.create_entity(college, project)

    # 创建专业
    majors = [
        Entity(
            "major_ai",
            EntityType.MAJOR,
            "人工智能",
            {"level": "undergraduate", "duration": 4, "required_credits": 160},
        ),
        Entity(
            "major_cs",
            EntityType.MAJOR,
            "计算机科学与技术",
            {"level": "undergraduate", "duration": 4, "required_credits": 160},
        ),
        Entity(
            "major_se",
            EntityType.MAJOR,
            "软件工程",
            {"level": "undergraduate", "duration": 4, "required_credits": 160},
        ),
        Entity(
            "major_ai_grad",
            EntityType.MAJOR,
            "人工智能（研究生）",
            {"level": "graduate", "duration": 3, "required_credits": 32},
        ),
    ]

    for major in majors:
        manager.create_entity(major, project)

    # 创建课程
    courses = [
        Entity(
            "course_ds",
            EntityType.COURSE,
            "数据结构",
            {"credits": 4, "type": "required", "semester": "3"},
        ),
        Entity(
            "course_ml",
            EntityType.COURSE,
            "机器学习",
            {"credits": 3, "type": "required", "semester": "6"},
        ),
        Entity(
            "course_dl",
            EntityType.COURSE,
            "深度学习",
            {"credits": 3, "type": "elective", "semester": "7"},
        ),
        Entity(
            "course_cv",
            EntityType.COURSE,
            "计算机视觉",
            {"credits": 3, "type": "elective", "semester": "7"},
        ),
        Entity(
            "course_nlp",
            EntityType.COURSE,
            "自然语言处理",
            {"credits": 3, "type": "elective", "semester": "7"},
        ),
        Entity(
            "course_os",
            EntityType.COURSE,
            "操作系统",
            {"credits": 4, "type": "required", "semester": "4"},
        ),
        Entity(
            "course_db",
            EntityType.COURSE,
            "数据库原理",
            {"credits": 3, "type": "required", "semester": "5"},
        ),
    ]

    for course in courses:
        manager.create_entity(course, project)

    # 创建关系
    relations = [
        Relation("major_ai", "college_cs", RelationType.BELONGS_TO, {}),
        Relation("major_cs", "college_cs", RelationType.BELONGS_TO, {}),
        Relation("major_se", "college_cs", RelationType.BELONGS_TO, {}),
        Relation("major_ai_grad", "college_cs", RelationType.BELONGS_TO, {}),
        Relation("major_ai", "course_ds", RelationType.CONTAINS, {}),
        Relation("major_ai", "course_ml", RelationType.CONTAINS, {}),
        Relation("major_ai", "course_dl", RelationType.CONTAINS, {}),
        Relation("major_ai", "course_cv", RelationType.CONTAINS, {}),
        Relation("major_ai", "course_nlp", RelationType.CONTAINS, {}),
        Relation("major_cs", "course_ds", RelationType.CONTAINS, {}),
        Relation("major_cs", "course_os", RelationType.CONTAINS, {}),
        Relation("major_cs", "course_db", RelationType.CONTAINS, {}),
        Relation("major_cs", "course_ml", RelationType.CONTAINS, {}),
        Relation("major_se", "course_ds", RelationType.CONTAINS, {}),
        Relation("major_se", "course_db", RelationType.CONTAINS, {}),
        Relation("course_ml", "course_ds", RelationType.PREREQUISITE, {}),
        Relation("course_dl", "course_ml", RelationType.PREREQUISITE, {}),
        Relation("course_cv", "course_dl", RelationType.PREREQUISITE, {}),
        Relation("course_nlp", "course_ml", RelationType.PREREQUISITE, {}),
    ]

    for relation in relations:
        manager.create_relation(relation, project)

    logger.info(f"Neo4j示例数据初始化完成 (项目: {project})")
    return True


# 全局实例
neo4j_manager = Neo4jManager()
