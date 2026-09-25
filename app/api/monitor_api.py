"""健康检查和监控API。"""

import time
from datetime import datetime

import psutil
from fastapi import APIRouter, status
from fastapi.responses import JSONResponse
from sqlalchemy import text

from ..core import get_config, get_logger
from ..core.cache import CacheFactory
from ..core.database import DatabaseFactory

logger = get_logger(__name__)

router = APIRouter(tags=["系统监控"])

# 服务启动时间
START_TIME = time.time()


def _check_dependencies() -> tuple[str, str, bool]:
    """检查外部依赖（数据库 + 缓存），返回 (db_status, cache_status, is_healthy)。"""
    # 检查数据库（SQLAlchemy 2.0 需用 text() 包裹裸 SQL）
    db_status = "healthy"
    try:
        with DatabaseFactory.session_scope() as session:
            session.execute(text("SELECT 1"))
    except Exception as e:
        db_status = f"unhealthy: {e}"

    # 检查缓存
    cache_status = "healthy"
    try:
        cache = CacheFactory.get_cache()
        cache.set("health_check", "ok", ttl=10)
        if cache.get("health_check") != "ok":
            cache_status = "unhealthy: read/write failed"
    except Exception as e:
        cache_status = f"unhealthy: {e}"

    return db_status, cache_status, db_status == "healthy" and cache_status == "healthy"


@router.get("/health", summary="健康检查")
async def health_check():
    """健康检查接口。

    用于负载均衡器和监控系统检查服务状态。
    """
    try:
        db_status, cache_status, is_healthy = _check_dependencies()

        return {
            "status": "healthy" if is_healthy else "unhealthy",
            "timestamp": datetime.utcnow().isoformat(),
            "uptime": int(time.time() - START_TIME),
            "checks": {
                "database": db_status,
                "cache": cache_status,
            },
        }
    except Exception as e:
        logger.error(f"健康检查失败: {e}")
        return {
            "status": "unhealthy",
            "error": str(e),
        }


@router.get("/health/live", summary="存活探针")
async def liveness_check():
    """存活探针：进程存活即 200，供容器/编排器判断是否重启。"""
    return {"status": "alive"}


@router.get("/health/ready", summary="就绪探针")
async def readiness_check():
    """就绪探针：依赖（DB/缓存）就绪返回 200，否则返回 503。

    与 /health 不同的是，这里以 HTTP 状态码表达就绪/未就绪，便于
    Kubernetes/编排器据此决定是否将流量路由到本实例。
    """
    db_status, cache_status, is_healthy = _check_dependencies()
    return JSONResponse(
        status_code=200 if is_healthy else status.HTTP_503_SERVICE_UNAVAILABLE,
        content={
            "status": "ready" if is_healthy else "not_ready",
            "checks": {"database": db_status, "cache": cache_status},
        },
    )


@router.get("/system/metrics", summary="系统指标")
async def metrics():
    """系统运行指标（JSON）。

    注意：Prometheus 文本格式的 `/metrics` 由 `legacy_api` 提供（含检索缓存指标），
    这里保留 CPU/内存/磁盘/缓存等结构化系统指标，挂到 `/system/metrics` 避免路径冲突。
    """
    try:
        # 系统指标
        cpu_percent = psutil.cpu_percent(interval=0.1)
        memory = psutil.virtual_memory()
        disk = psutil.disk_usage("/")

        # 缓存统计
        cache_stats = {}
        try:
            cache = CacheFactory.get_cache()
            cache_stats = cache.get_stats()
        except Exception:
            pass

        return {
            "timestamp": datetime.utcnow().isoformat(),
            "uptime": int(time.time() - START_TIME),
            "system": {
                "cpu_percent": cpu_percent,
                "memory": {
                    "total": memory.total,
                    "available": memory.available,
                    "percent": memory.percent,
                    "used": memory.used,
                },
                "disk": {
                    "total": disk.total,
                    "used": disk.used,
                    "free": disk.free,
                    "percent": disk.percent,
                },
            },
            "cache": cache_stats,
        }
    except Exception as e:
        logger.error(f"获取指标失败: {e}")
        return {"error": str(e)}


@router.get("/info", summary="系统信息")
async def system_info():
    """系统信息接口。"""
    return {
        "name": "智能学业问答系统",
        "version": "1.0.0",
        "python": "3.10+",
        "framework": "FastAPI",
        "features": [
            "RAG问答",
            "混合检索",
            "多智能体",
            "对话管理",
            "知识库管理",
        ],
        "config": {
            "llm_provider": get_config("llm.provider", "tongyi"),
            "multi_agent_enabled": get_config("multi_agent.enabled", False),
            "cache_enabled": get_config("cache.enabled", True),
        },
    }
