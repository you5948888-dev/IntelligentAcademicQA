"""应用主入口。

使用新的工程规范：
- 日志工厂
- 异常工厂
- 配置工厂
- 缓存工厂
- 认证模块
- 工具注册
"""

from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .core import LoggerFactory, ConfigFactory, get_logger, DatabaseFactory
from .core.cache import CacheFactory
from .middleware import register_exception_handlers, register_request_logging
from .middleware.rate_limit import register_rate_limit
from .tools import register_builtin_tools
from .api.conversation_api import router as conversation_router
from .api.feedback_api import router as feedback_router
from .api.knowledge_base_api import router as knowledge_base_router
from .api.agent_api import router as agent_router
from .api.auth_api import router as auth_router
from .api.monitor_api import router as monitor_router
from .api.advanced_api import router as advanced_router


# 初始化日志
LoggerFactory.initialize(log_level="INFO")

# 初始化配置
config = ConfigFactory.load("config/config.yaml")

# 获取logger
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理。"""
    logger.info("应用启动中...")
    
    # 确保必要的目录存在
    data_dir = Path(config.get("paths.data", "data"))
    data_dir.mkdir(parents=True, exist_ok=True)
    
    logs_dir = Path(config.get("logging.dir", "logs"))
    logs_dir.mkdir(parents=True, exist_ok=True)
    
    # 初始化数据库
    database_url = config.get("database.url", "sqlite:///data/app.db")
    DatabaseFactory.initialize(database_url)
    DatabaseFactory.create_tables()
    
    # 初始化缓存
    CacheFactory.get_cache()
    
    # 注册内置工具
    register_builtin_tools()
    
    logger.info("应用启动完成")
    
    yield
    
    # 清理资源
    DatabaseFactory.close()
    CacheFactory.reset()
    
    logger.info("应用关闭中...")


def create_app() -> FastAPI:
    """创建FastAPI应用。
    
    Returns:
        FastAPI实例
    """
    app = FastAPI(
        title="智能学业问答系统",
        description="基于RAG的高校智能学业问答系统",
        version="1.0.0",
        lifespan=lifespan,
    )
    
    # CORS中间件
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # 注册中间件
    register_exception_handlers(app)
    register_request_logging(app)
    register_rate_limit(app)
    
    # 注册路由
    # 监控路由（无需认证）
    app.include_router(monitor_router)
    
    # 认证路由
    app.include_router(auth_router)
    
    # 业务路由
    app.include_router(conversation_router)
    app.include_router(feedback_router)
    app.include_router(knowledge_base_router)
    app.include_router(agent_router)
    
    # 高级功能路由
    app.include_router(advanced_router)
    
    logger.info("FastAPI应用创建完成")
    
    return app


# 创建应用实例
app = create_app()


if __name__ == "__main__":
    host = config.get("server.host", "127.0.0.1")
    port = config.get("server.port", 8089)
    
    logger.info(f"启动服务器: {host}:{port}")
    
    uvicorn.run(
        "app.main:app",
        host=host,
        port=port,
        reload=config.get("server.reload", False),
    )
