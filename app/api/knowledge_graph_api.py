"""知识图谱API。

图谱由知识库文档元数据构建，因此这里只提供查询与重建能力：
- 概览：节点/关系数量统计
- 节点检索：按关键词与类型查找节点
- 邻居子图：查看某个节点的关联网络
- 重建：知识库批量变更后手动刷新图谱

异常统一交给全局异常处理器兜底：内部细节只进日志，不通过 HTTP 响应泄漏。
"""

import asyncio

from fastapi import APIRouter, Query

from ..core import get_logger
from ..services.knowledge_graph_service import KnowledgeGraphService

logger = get_logger(__name__)

router = APIRouter(prefix="/api/knowledge-graph", tags=["知识图谱"])


@router.get("/overview", summary="知识图谱概览")
async def get_overview():
    """返回节点与关系的数量统计。"""
    return {"status": "success", "data": KnowledgeGraphService.overview()}


@router.get("/nodes", summary="检索知识图谱节点")
async def search_nodes(
    keyword: str = Query("", description="节点名称关键词，留空返回全部"),
    node_type: str | None = Query(
        None,
        description="节点类型：college（学院）/ major（专业）/ doc_type（文档类型）/ document（文档）",
    ),
    limit: int = Query(20, ge=1, le=100, description="返回节点数量上限"),
):
    """按关键词与节点类型检索图谱节点。"""
    nodes = KnowledgeGraphService.search_nodes(keyword, node_type, limit)
    return {"status": "success", "data": {"total": len(nodes), "nodes": nodes}}


@router.get("/neighbors", summary="查询节点邻居子图")
async def get_neighbors(
    node_id: str = Query(..., description="节点ID，可从 /nodes 接口获取"),
    depth: int = Query(1, ge=1, le=3, description="展开层数"),
):
    """返回以某节点为中心的邻居子图（节点 + 边）。"""
    return {"status": "success", "data": KnowledgeGraphService.get_neighbors(node_id, depth)}


@router.post("/rebuild", summary="重建知识图谱")
async def rebuild():
    """依据当前知识库重新构建图谱。

    知识库批量导入、删除文档后调用，可让图谱与知识库保持一致；
    日常上传/删除文档会自动刷新，通常无需手动调用。
    """
    overview = await asyncio.to_thread(KnowledgeGraphService.rebuild_from_corpus)
    return {"status": "success", "data": overview}
