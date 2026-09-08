"""知识库扫描API。"""

from fastapi import APIRouter, HTTPException

from ..core import get_logger
from ..services.scanner_service import get_scanner, scan_knowledge_base

logger = get_logger(__name__)

router = APIRouter(prefix="/api/knowledge-base", tags=["知识库扫描"])


@router.post("/scan", summary="扫描知识库")
async def scan():
    """扫描knowledge_base目录并索引新文件

    用法：
    - 把文件放到 knowledge_base/ 目录
    - 调用此接口自动扫描和索引
    """
    try:
        result = scan_knowledge_base()
        return {"status": "success", "data": result}
    except Exception as e:
        logger.error(f"扫描失败: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/scan/status", summary="获取扫描状态")
async def get_scan_status():
    """获取扫描状态"""
    try:
        scanner = get_scanner()
        status = scanner.get_scan_status()
        return {"status": "success", "data": status}
    except Exception as e:
        logger.error(f"获取状态失败: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e
