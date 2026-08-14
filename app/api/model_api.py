"""模型管理API"""

from typing import Optional
from pydantic import BaseModel, Field
from fastapi import APIRouter, HTTPException

from ..models import (
    model_config_manager,
    get_network_type,
    is_internal_available,
)
from ..core import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/models", tags=["模型管理"])


@router.get("/status", summary="获取模型状态")
async def get_model_status():
    """获取当前模型状态和网络环境"""
    network_type = get_network_type()
    internal_available = is_internal_available()
    
    # 获取各类型默认模型
    llm_config = model_config_manager.get_default("llm")
    embedding_config = model_config_manager.get_default("embedding")
    
    return {
        "status": "success",
        "data": {
            "network": {
                "type": network_type,
                "internal_available": internal_available,
            },
            "models": {
                "llm": {
                    "id": model_config_manager.defaults.get("llm"),
                    "name": llm_config.name if llm_config else None,
                    "network": llm_config.network if llm_config else None,
                },
                "embedding": {
                    "id": model_config_manager.defaults.get("embedding"),
                    "name": embedding_config.name if embedding_config else None,
                    "network": embedding_config.network if embedding_config else None,
                },
            },
        },
    }


@router.get("", summary="列出所有模型")
async def list_models(
    model_type: Optional[str] = None,
):
    """列出所有可用模型"""
    models = model_config_manager.list_models(model_type)
    return {"status": "success", "data": models}


class SetDefaultRequest(BaseModel):
    """设置默认模型请求"""
    model_id: str = Field(..., description="模型ID")


@router.put("/{model_type}/default", summary="设置默认模型")
async def set_default(model_type: str, request: SetDefaultRequest):
    """设置默认模型"""
    success = model_config_manager.set_default(model_type, request.model_id)
    if not success:
        raise HTTPException(status_code=404, detail="模型不存在")
    
    return {"status": "success", "message": f"已设置默认{model_type}模型: {request.model_id}"}


@router.get("/network", summary="检测网络环境")
async def detect_network():
    """检测当前网络环境"""
    network_type = get_network_type()
    internal_available = is_internal_available()
    
    return {
        "status": "success",
        "data": {
            "network_type": network_type,
            "internal_available": internal_available,
            "internal_api": "http://1.194.201.134:50178",
        },
    }
