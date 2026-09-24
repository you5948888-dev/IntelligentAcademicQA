"""应用主入口。"""

from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .api.advanced_api import router as advanced_router
from .api.agent_api import router as agent_router
from .api.auth_api import router as auth_router
from .api.chat_api import router as chat_router
from .api.conversation_api import router as conversation_router
from .api.enterprise_api import router as enterprise_router
from .api.evaluation_api import router as evaluation_router
from .api.feedback_api import router as feedback_router
from .api.knowledge_base_api import router as knowledge_base_router
from .api.knowledge_graph_api import router as knowledge_graph_router
from .api.model_api import router as model_router
from .api.monitor_api import router as monitor_router
from .api.profile_api import router as profile_router
from .api.scanner_api import router as scanner_router
from .core import ConfigFactory, DatabaseFactory, LoggerFactory, get_config, get_logger
from .core.cache import CacheFactory
from .middleware import register_exception_handlers, register_request_logging
from .middleware.rate_limit import register_rate_limit
from .tools import register_builtin_tools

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

    knowledge_base_dir = Path("knowledge_base")
    knowledge_base_dir.mkdir(parents=True, exist_ok=True)

    # 初始化数据库
    database_url = config.get("database.url", "sqlite:///data/app.db")
    DatabaseFactory.initialize(database_url)
    DatabaseFactory.create_tables()

    # 初始化缓存
    CacheFactory.get_cache()

    # 注册内置工具
    register_builtin_tools()

    # 自动扫描知识库（启动时）
    try:
        from .services.scanner_service import scan_knowledge_base

        result = scan_knowledge_base()
        logger.info(f"知识库扫描完成: {result}")
    except Exception as e:
        logger.warning(f"知识库扫描跳过: {e}")

    # 依据知识库语料构建知识图谱（启动时）
    try:
        from .services.knowledge_graph_service import KnowledgeGraphService

        overview = KnowledgeGraphService.rebuild_from_corpus()
        logger.info(f"知识图谱构建完成: {overview}")
    except Exception as e:
        logger.warning(f"知识图谱构建跳过: {e}")

    logger.info("应用启动完成")

    yield

    # 清理资源
    DatabaseFactory.close()
    CacheFactory.reset()

    logger.info("应用关闭中...")


def create_app() -> FastAPI:
    """创建FastAPI应用。"""
    app = FastAPI(
        title="AgentFlow - AI问答系统",
        description="基于RAG的智能问答系统，支持多模型切换",
        version="1.0.0",
        lifespan=lifespan,
    )

    # CORS中间件（来源支持从配置 server.cors_origins / 环境变量 CORS_ORIGINS 读取）
    cors_origins = get_config("server.cors_origins", ["*"])
    if isinstance(cors_origins, str):
        cors_origins = [o.strip() for o in cors_origins.split(",") if o.strip()]
    cors_origins = cors_origins or ["*"]

    # 允许携带凭证时，需使用具体源而非通配符 `*`
    allow_credentials = "*" not in cors_origins
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=allow_credentials,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 注册中间件
    register_exception_handlers(app)
    register_request_logging(app)
    register_rate_limit(app)

    # 注册路由
    app.include_router(monitor_router)
    app.include_router(auth_router)
    app.include_router(model_router)
    app.include_router(chat_router)
    app.include_router(conversation_router)
    app.include_router(feedback_router)
    app.include_router(knowledge_base_router)
    app.include_router(knowledge_graph_router)
    app.include_router(scanner_router)
    app.include_router(agent_router)
    app.include_router(advanced_router)
    app.include_router(evaluation_router)
    app.include_router(profile_router)
    app.include_router(enterprise_router)

    # 静态文件
    app.mount("/static", StaticFiles(directory="templates"), name="static")

    # 页面路由
    @app.get("/")
    async def index():
        return FileResponse("templates/agentflow.html")

    @app.get("/admin/knowledge")
    async def knowledge_admin():
        return FileResponse("templates/knowledge_admin.html")

    logger.info("FastAPI应用创建完成")

    return app


# 创建应用实例
app = create_app()


if __name__ == "__main__":
    # 必须以模块方式启动：`python -m app.main`（本文件使用包内相对导入，
    # 直接 `python app/main.py` 会因缺少父包而 ImportError）。
    host = config.get("server.host", "127.0.0.1")
    port = config.get("server.port", 8089)

    logger.info(f"启动服务器: {host}:{port}")

    if config.get("server.reload", False):
        # reload 需要 uvicorn 传入 import string 自行拉起子进程，无法直接复用 app 实例。
        uvicorn.run("app.main:app", host=host, port=port, reload=True)
    else:
        # 直接传实例，避免 uvicorn 再导入一次 app.main（重复加载配置与创建应用）。
        uvicorn.run(app, host=host, port=port)
