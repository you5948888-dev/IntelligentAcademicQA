"""智能体管理API路由。

提供智能体管理和调试接口：
- 获取智能体信息
- 路由配置
- 路由测试
"""

from typing import Optional, List
from pydantic import BaseModel, Field

from fastapi import APIRouter, HTTPException, Query

from ..services.qa_service import QAService
from ..core import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/agents", tags=["智能体管理"])


class UpdateRoutingConfigRequest(BaseModel):
    """更新路由配置请求。"""
    enabled: Optional[bool] = Field(None, description="是否启用多智能体")
    mode: Optional[str] = Field(None, pattern="^(auto|always|never)$", description="模式")
    threshold: Optional[float] = Field(None, ge=0, le=1, description="复杂度阈值")
    agents: Optional[List[str]] = Field(None, description="启用的智能体列表")


@router.get("", summary="获取智能体列表")
async def get_agents():
    """获取所有智能体信息。"""
    try:
        agents = QAService.get_agents_info()
        return {"status": "success", "data": agents}
    except Exception as e:
        logger.error(f"获取智能体列表失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/routing/test", summary="测试路由判断")
async def test_routing(
    query: str = Query(..., description="测试问题"),
):
    """测试问题的路由判断结果。
    
    用于调试和理解路由逻辑。
    """
    try:
        routing_info = QAService.get_routing_info(query)
        return {"status": "success", "data": routing_info}
    except Exception as e:
        logger.error(f"路由测试失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/routing/config", summary="获取路由配置")
async def get_routing_config():
    """获取当前路由配置。"""
    try:
        from ..core import get_config
        config = get_config("multi_agent", {})
        return {"status": "success", "data": config}
    except Exception as e:
        logger.error(f"获取路由配置失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.put("/routing/config", summary="更新路由配置")
async def update_routing_config(request: UpdateRoutingConfigRequest):
    """更新路由配置。
    
    支持运行时动态调整。
    """
    try:
        config = QAService.update_routing_config(
            enabled=request.enabled,
            mode=request.mode,
            threshold=request.threshold,
            agents=request.agents,
        )
        return {"status": "success", "data": config}
    except Exception as e:
        logger.error(f"更新路由配置失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/routing/examples", summary="获取路由示例")
async def get_routing_examples():
    """获取不同类型问题的路由示例。
    
    用于理解路由逻辑。
    """
    examples = [
        {
            "type": "简单问题",
            "query": "人工智能专业毕业学分要求是什么？",
            "expected_mode": "simple",
            "reason": "单一问题，无复杂关键词"
        },
        {
            "type": "简单问题",
            "query": "奖学金申请条件",
            "expected_mode": "simple",
            "reason": "简短直接的问题"
        },
        {
            "type": "复杂问题",
            "query": "对比人工智能和计算机专业的培养方案有什么区别？",
            "expected_mode": "multi_agent",
            "reason": "包含'对比'和'区别'，涉及两个专业"
        },
        {
            "type": "复杂问题",
            "query": "分析一下软件工程专业的优缺点，并推荐一些相关课程",
            "expected_mode": "multi_agent",
            "reason": "包含'分析'、'优缺点'、'推荐'多个复杂关键词"
        },
        {
            "type": "复杂问题",
            "query": "我应该选人工智能还是数据科学？哪个更好就业？",
            "expected_mode": "multi_agent",
            "reason": "包含'应该选'、'还是'、'哪个好'，涉及对比和建议"
        },
    ]
    
    return {"status": "success", "data": examples}
