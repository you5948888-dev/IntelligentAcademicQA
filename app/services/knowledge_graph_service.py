"""知识图谱服务。

把知识库文档表当作唯一事实源来构建进程内知识图谱，并对外提供图谱查询能力。

设计要点：
- 图谱数据全部来自真实语料（documents 表），不做示例数据兜底；
- 知识库为空时图谱就是空图，查询如实返回「未找到」，而不是给出编造的专业信息；
- 知识库发生上传、删除、重建后调用 `rebuild_from_corpus()` 刷新图谱。
"""

from typing import Any, Dict, List

from ..core import get_logger
from ..core.database import DatabaseFactory
from ..knowledge_graph import EntityType, KnowledgeGraph, RelationType, knowledge_graph
from ..models import Document

logger = get_logger(__name__)

# 已归档文档不参与建图（取值与 KnowledgeBaseService 的 DocumentStatus.ARCHIVED 一致）。
ARCHIVED_STATUS = "archived"


class KnowledgeGraphService:
    """知识图谱服务。"""

    @classmethod
    def get_graph(cls) -> KnowledgeGraph:
        """获取全局图谱实例。"""
        return knowledge_graph

    @classmethod
    def _load_corpus(cls) -> List[Dict[str, Any]]:
        """读取知识库语料记录（图谱的唯一数据来源）。"""
        with DatabaseFactory.session_scope() as session:
            documents = session.query(Document).filter(Document.status != ARCHIVED_STATUS).all()
            return [
                {
                    "doc_id": document.id,
                    "source_file": document.filename,
                    "doc_type": document.doc_type,
                    "college": document.college,
                    "major": document.major,
                    "student_level": document.student_level,
                    "chunk_count": document.chunk_count,
                    "status": document.status,
                }
                for document in documents
            ]

    @classmethod
    def rebuild_from_corpus(cls) -> Dict[str, Any]:
        """依据当前知识库重建图谱，返回图谱概览。"""
        try:
            records = cls._load_corpus()
        except Exception as exc:
            # 数据库不可用时保持空图，避免「图里有数据、知识库里没有」的假象。
            logger.warning(f"读取知识库语料失败，知识图谱保持为空: {exc}")
            knowledge_graph.clear()
            return knowledge_graph.overview()

        overview = knowledge_graph.build_from_documents(records)
        logger.info(
            f"知识图谱重建完成: {overview['total_nodes']} 节点 / {overview['total_relations']} 关系"
        )
        return overview

    @classmethod
    def _ensure_graph_ready(cls) -> None:
        """图谱为空时按需构建一次。

        应用启动（lifespan）会显式重建；这里兜底覆盖脚本、CLI 等没走启动流程的
        场景，否则知识图谱工具在真实进程里会永远返回「未找到」。
        """
        if knowledge_graph.entities:
            return

        # 这类进程通常还没初始化数据库，按脚本约定的方式引导一次，否则读不到语料
        try:
            if not DatabaseFactory._initialized:
                from ..core import ConfigFactory

                config = ConfigFactory.load("config/config.yaml")
                DatabaseFactory.initialize(config.get("database.url", "sqlite:///data/app.db"))
                DatabaseFactory.create_tables()
        except Exception as exc:
            logger.warning(f"知识图谱按需构建前引导数据库失败: {exc}")

        cls.rebuild_from_corpus()

    @classmethod
    def overview(cls) -> Dict[str, Any]:
        """图谱概览。"""
        cls._ensure_graph_ready()
        return knowledge_graph.overview()

    @classmethod
    def search_nodes(
        cls,
        keyword: str = "",
        node_type: str | None = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """按关键词与节点类型检索节点。"""
        cls._ensure_graph_ready()
        return [
            {
                "id": entity.id,
                "name": entity.name,
                "type": entity.type.value,
                "properties": entity.properties,
            }
            for entity in knowledge_graph.search_nodes(keyword, node_type, limit)
        ]

    @classmethod
    def get_neighbors(cls, node_id: str, depth: int = 1) -> Dict[str, Any]:
        """获取以某节点为中心的邻居子图。"""
        cls._ensure_graph_ready()
        return knowledge_graph.get_neighbors(node_id, depth)

    @classmethod
    def major_info(cls, major_name: str) -> Dict[str, Any]:
        """专业信息：图谱中的专业节点 + 该专业在知识库中的真实文档。"""
        cls._ensure_graph_ready()
        info = knowledge_graph.get_major_info(major_name)
        if "error" in info:
            return info

        documents = []
        for related in knowledge_graph.get_related_entities(info["id"], RelationType.RELATES_TO):
            entity = related["entity"]
            if entity.type != EntityType.DOCUMENT:
                continue
            documents.append(
                {
                    "name": entity.name,
                    "doc_type": entity.properties.get("doc_type"),
                    "student_level": entity.properties.get("student_level"),
                    "chunk_count": entity.properties.get("chunk_count", 0),
                }
            )

        documents.sort(key=lambda item: item["name"])
        info["documents"] = documents
        info["document_count"] = len(documents)
        return info
