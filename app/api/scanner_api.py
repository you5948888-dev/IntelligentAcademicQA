"""知识库扫描API。

异常统一交给全局异常处理器兜底：内部细节只进日志，不通过 HTTP 响应泄漏。
"""

import asyncio

from fastapi import APIRouter

from ..core import get_logger
from ..services.scanner_service import get_scanner, scan_knowledge_base

logger = get_logger(__name__)

router = APIRouter(prefix="/api/knowledge-base", tags=["知识库扫描"])


@router.post("/scan", summary="扫描知识库")
async def scan():
    """扫描 knowledge_base 目录，把新文件登记为待索引文档。

    用法：
    - 把文件放到 knowledge_base/ 目录
    - 调用此接口登记，再调用 /api/knowledge-base/reindex 建立向量索引
    """
    result = await asyncio.to_thread(scan_knowledge_base)
    return {"status": "success", "data": result}


@router.get("/scan/status", summary="获取扫描状态")
async def get_scan_status():
    """获取扫描状态"""
    status = get_scanner().get_scan_status()
    return {"status": "success", "data": status}
