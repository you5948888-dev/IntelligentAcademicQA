"""企业级API接口。

提供企业级管理功能。
"""

from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field

from fastapi import APIRouter, HTTPException, Query, Depends

from ..enterprise import (
    db_manager,
    redis_manager,
    message_queue,
    rbac_manager,
    audit_logger,
    circuit_manager,
    rate_limiter,
    AuditAction,
    AuditLevel,
    Permission,
)
from ..core import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/enterprise", tags=["企业管理"])


# ========== 健康检查 ==========

@router.get("/health", summary="系统健康检查")
async def health_check():
    """全面的系统健康检查。"""
    return {
        "status": "healthy",
        "components": {
            "database": db_manager.health_check(),
            "redis": redis_manager.health_check(),
            "message_queue": message_queue.health_check(),
        },
    }


@router.get("/metrics", summary="系统指标")
async def get_metrics():
    """获取系统指标。"""
    return {
        "database": db_manager.stats,
        "redis": redis_manager.get_stats(),
        "message_queue": message_queue.get_stats(),
        "audit": audit_logger.get_stats(),
        "rate_limiter": rate_limiter.get_stats(),
        "circuit_breakers": circuit_manager.get_all_stats(),
    }


# ========== RBAC管理 ==========

class AssignRoleRequest(BaseModel):
    """分配角色请求。"""
    user_id: str = Field(..., description="用户ID")
    role_name: str = Field(..., description="角色名称")


@router.get("/rbac/roles", summary="获取所有角色")
async def get_roles():
    """获取所有角色。"""
    return {
        "status": "success",
        "data": rbac_manager.get_all_roles(),
    }


@router.post("/rbac/assign", summary="分配角色")
async def assign_role(request: AssignRoleRequest):
    """分配角色给用户。"""
    success = rbac_manager.assign_role(request.user_id, request.role_name)
    
    if not success:
        raise HTTPException(status_code=400, detail="角色不存在")
    
    # 记录审计日志
    audit_logger.log(
        action=AuditAction.USER_UPDATE,
        user_id=request.user_id,
        details={"role": request.role_name},
    )
    
    return {"status": "success"}


@router.get("/rbac/user/{user_id}/permissions", summary="获取用户权限")
async def get_user_permissions(user_id: str):
    """获取用户权限。"""
    roles = rbac_manager.get_user_roles(user_id)
    permissions = rbac_manager.get_user_permissions(user_id)
    
    return {
        "status": "success",
        "data": {
            "user_id": user_id,
            "roles": roles,
            "permissions": [p.value for p in permissions],
        },
    }


# ========== 审计日志 ==========

@router.get("/audit/logs", summary="获取审计日志")
async def get_audit_logs(
    action: Optional[str] = Query(None, description="动作过滤"),
    user_id: Optional[str] = Query(None, description="用户ID过滤"),
    level: Optional[str] = Query(None, description="级别过滤"),
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
):
    """获取审计日志。"""
    action_enum = AuditAction(action) if action else None
    level_enum = AuditLevel(level) if level else None
    
    logs = audit_logger.get_logs(
        action=action_enum,
        user_id=user_id,
        level=level_enum,
        limit=limit,
        offset=offset,
    )
    
    return {
        "status": "success",
        "data": logs,
    }


@router.get("/audit/stats", summary="获取审计统计")
async def get_audit_stats():
    """获取审计统计。"""
    return {
        "status": "success",
        "data": audit_logger.get_stats(),
    }


@router.get("/audit/user/{user_id}/activity", summary="获取用户活动")
async def get_user_activity(user_id: str, limit: int = Query(50)):
    """获取用户活动记录。"""
    return {
        "status": "success",
        "data": audit_logger.get_user_activity(user_id, limit),
    }


# ========== 熔断器管理 ==========

@router.get("/circuit-breakers", summary="获取熔断器状态")
async def get_circuit_breakers():
    """获取所有熔断器状态。"""
    return {
        "status": "success",
        "data": circuit_manager.get_all_stats(),
    }


@router.post("/circuit-breakers/{name}/reset", summary="重置熔断器")
async def reset_circuit_breaker(name: str):
    """重置指定熔断器。"""
    breaker = circuit_manager.breakers.get(name)
    if not breaker:
        raise HTTPException(status_code=404, detail="熔断器不存在")
    
    breaker.reset()
    return {"status": "success"}


# ========== 限流器管理 ==========

@router.get("/rate-limiters/stats", summary="获取限流器统计")
async def get_rate_limiter_stats():
    """获取限流器统计。"""
    return {
        "status": "success",
        "data": rate_limiter.get_stats(),
    }
