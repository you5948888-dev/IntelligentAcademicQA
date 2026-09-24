"""系统 Web 入口。

答辩定位：
- 页面入口：首页聊天页 `/`、调试页 `/debug`。
- 问答入口：`/chat/stream` 接收问题并流式返回答案。
- 知识库维护：`/upload` 上传入库，`/reindex` 全量重建向量库。
- 溯源与运维：`/source/preview` 查看原文，`/system/cache/*` 查看或清空检索缓存。
"""

import asyncio
import os
import time
import uuid
from contextlib import asynccontextmanager
from contextvars import ContextVar
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.core.logger import get_logger
from app.monitoring.prometheus import get_metrics, get_metrics_content_type, track_request
from indexing import (
    SUPPORTED_EXTENSIONS,
    ensure_directories,
)
from rag_eval_cache import chat_history, invoke_rag
from retrieve import get_retrieval_cache_stats, reset_retrieval_caches
from source_preview_service import load_source_preview_payload

logger = get_logger("rag.api")

# 当前请求的关联 ID（ContextVar），供同一请求内日志/异常关联排障；响应头 X-Request-Id 透出。
_request_id_var: ContextVar[str] = ContextVar("rag_request_id", default="")

# 预警：app 包是独立命名空间（app/__init__.py 为空），导入其监控模块不会触发
# 整棵 app/langchain 依赖树，确保部署入口保持轻量。

BASE_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = BASE_DIR / "templates"
# 答辩提示：FastAPI 只负责“接请求、调服务、返回结果”，真正的 RAG 逻辑在 retrieval/ 目录。
# 运行时内存中的会话历史：key=conversation_id，value=该会话的消息列表。
conversation_histories: dict[int, list[dict]] = {}

# 内存态会话的容量上限，避免长期运行无限增长：每个会话最多保留 N 条消息，
# 全局会话数超过上限时淘汰最久未用（字典序首项）。数值可保守调整以权衡记忆长度与内存。
MAX_CONVERSATIONS = 100
MAX_CONVERSATION_MESSAGES = 50


def trim_session_history(
    histories: dict[int, list[dict]],
    conversation_id: int,
    max_conversations: int = MAX_CONVERSATIONS,
    max_messages: int = MAX_CONVERSATION_MESSAGES,
) -> list[dict]:
    """取某会话历史并施加容量上限：会话数超限淘汰最旧会话，单会话超限截断最旧消息。"""
    if conversation_id not in histories and len(histories) >= max_conversations:
        histories.pop(next(iter(histories)))
    history = histories.setdefault(conversation_id, [])
    if len(history) > max_messages:
        del history[: len(history) - max_messages]
    return history


@asynccontextmanager
async def lifespan(_: FastAPI):
    """服务启动/关闭生命周期。

    答辩说法：系统启动时先确保目录存在，再清掉旧缓存，保证本次演示检索的是当前知识库。
    """

    ensure_directories()
    reset_retrieval_caches()
    # 服务重启后清理内存态会话，避免旧进程残留上下文污染新会话。
    conversation_histories.clear()
    yield


app = FastAPI(title="Intelligent Academic Q&A System", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(TEMPLATE_DIR)), name="static")


class RequestMetricsMiddleware:
    """轻量 ASGI 请求指标中间件。

    覆盖目的：只读取响应起始帧的 HTTP 状态码并打点，不透传/缓冲响应体，
    因此不会破坏 `/chat/stream` 的 SSE 流式输出（BaseHTTPMiddleware 会 buffer 响应体，需避免）。

    `/metrics` 自身被 Prometheus 周期性抓取，会污染请求计数，这里主动跳过。
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] == "/metrics":
            return await self.app(scope, receive, send)

        start = time.time()
        status = 500
        path = scope.get("path", "")
        method = scope.get("method", "")
        request_id = uuid.uuid4().hex[:16]
        rid_token = _request_id_var.set(request_id)

        # 业界标准安全响应头（跨 API 与页面统一注入）。
        # 注意不含 Content-Security-Policy：模板页含内联 <style>/<script> 与外链 CDN，
        # 全局 CSP 会破坏前端；如需启用请走 per-page nonce 方案。
        security_headers = [
            (b"x-content-type-options", b"nosniff"),
            (b"x-frame-options", b"DENY"),
            (b"referrer-policy", b"strict-origin-when-cross-origin"),
            (b"permissions-policy", b"camera=(), microphone=(), geolocation=()"),
            (b"cross-origin-opener-policy", b"same-origin"),
            (b"cross-origin-resource-policy", b"same-origin"),
            (b"x-permitted-cross-domain-policies", b"none"),
            (b"x-request-id", request_id.encode()),
        ]

        async def wrapped_send(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                track_request(method, path, status, time.time() - start)
                existing = {name.lower() for name, _ in message["headers"]}
                message["headers"].extend(kv for kv in security_headers if kv[0] not in existing)
            await send(message)

        try:
            await self.app(scope, receive, wrapped_send)
        except Exception:
            track_request(method, path, status, time.time() - start)
            raise
        finally:
            _request_id_var.reset(rid_token)


app.add_middleware(RequestMetricsMiddleware)


def error_json(message: str, status_code: int = 400, **extra) -> JSONResponse:
    """统一错误响应格式，方便前端按 `status/message/detail` 展示错误。"""

    payload = {"status": "error", "message": message}
    payload.update({key: value for key, value in extra.items() if value is not None})
    return JSONResponse(status_code=status_code, content=payload)


@app.exception_handler(HTTPException)
async def http_exception_handler(_: Request, exc: HTTPException):
    detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
    return error_json(detail, status_code=exc.status_code, detail=exc.detail)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    # 未处理异常：详情只进日志（已脱敏），响应返回通用提示，避免泄露内部路径/报错。
    rid = _request_id_var.get()
    logger.exception("未捕获异常 request_id=%s %s %s", rid, request.method, request.url.path)
    return error_json("服务器内部错误，请稍后重试或联系管理员", status_code=500)


class RetrievalOptions(BaseModel):
    """前端可调的检索参数，便于答辩时演示不同检索策略。"""

    search_type: str = Field(default="hybrid")
    top_k: int = Field(default=6, ge=3, le=12)
    multi_query: bool = True
    hyde: bool = True
    rerank: bool = True


class ChatRequest(BaseModel):
    query: str
    conversation_id: int = 1
    options: RetrievalOptions = RetrievalOptions()


class SourcePreviewRequest(BaseModel):
    file_path: str
    page: int | None = None
    source_file: str | None = None


@app.get("/")
async def homepage():
    """聊天主页面，普通用户入口。"""

    return FileResponse(
        str(TEMPLATE_DIR / "chat_index.html"),
        headers={
            "Cache-Control": "no-store, no-cache,must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@app.get("/debug")
async def debug_page():
    """调试页面，用来演示检索参数、候选片段和耗时。"""

    return FileResponse(
        str(TEMPLATE_DIR / "naive_index.html"),
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@app.post("/chat/stream")
async def stream_response(payload: ChatRequest):
    """核心问答接口：校验问题、取会话历史、调用 RAG 流式生成。"""
    query = payload.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="问题不能为空")
    if len(query) > 512:
        raise HTTPException(status_code=400, detail="问题过长，请控制在512字以内")

    options = (
        payload.options.model_dump()
        if hasattr(payload.options, "model_dump")
        else payload.options.dict()
    )
    # options 会传入 retrieval.pipeline.retrieve_documents：
    # - search_type：向量/混合检索方式
    # - top_k：最终保留多少条证据
    # - multi_query / hyde / rerank：答辩演示时可开关的增强策略。
    # 每个 conversation_id 使用独立历史，确保多会话互不干扰；并施加容量上限防止内存无限增长。
    history = trim_session_history(conversation_histories, payload.conversation_id)
    return StreamingResponse(
        invoke_rag(query, payload.conversation_id, history, options),
        media_type="text/plain; charset=utf-8",
    )


@app.post("/source/preview")
async def source_preview(payload: SourcePreviewRequest):
    """溯源预览接口：根据检索结果中的文件路径和页码展示原文。"""

    try:
        return JSONResponse(
            load_source_preview_payload(payload.file_path, payload.page, payload.source_file)
        )
    except Exception:
        logger.exception("原文预览加载异常")
        return error_json("原文预览加载失败，文件不存在或格式不支持", status_code=500)


@app.post("/upload")
async def upload_documents(files: list[UploadFile] = File(...)):
    """上传文档并增量写入向量库：登记元数据 -> 解析切块 -> 向量化入库 -> 清缓存。

    刻意复用 `KnowledgeBaseService.upload_document`（与 `/api/knowledge-base/upload`
    同一个服务层），让「部署入口 app.py」和「应用入口 app/main.py」两条上传链路的
    元数据识别、数据库登记、知识图谱刷新行为完全一致，避免同一份知识库出现两套元数据。
    """

    ensure_directories()
    if not files:
        return error_json("请至少上传一个文件")

    from app.services.knowledge_base_service import KnowledgeBaseService

    uploaded: list[dict] = []
    unsupported_files: list[str] = []
    failed_files: list[str] = []

    for upload in files:
        filename = upload.filename or "未命名文件"
        # 第一层校验：只允许系统能解析的文档格式进入知识库。
        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            unsupported_files.append(filename)
            continue

        # 单文件大小上限（默认 50MB），分块读取并累计字节数，超出即中止，避免读入超大文件。
        max_bytes = int(float(os.getenv("MAX_UPLOAD_SIZE_MB", "50")) * 1024 * 1024)
        content = b""
        while True:
            chunk = upload.file.read(1024 * 1024)
            if not chunk:
                break
            content += chunk
            if max_bytes > 0 and len(content) > max_bytes:
                # 大小超限由全局 HTTPException handler 转为 JSON 响应。
                raise HTTPException(
                    status_code=413,
                    detail=f"文件 {filename} 超过大小限制（{max_bytes / (1024 * 1024):.1f}MB）",
                )

        try:
            uploaded.append(
                await asyncio.to_thread(
                    KnowledgeBaseService.upload_document,
                    file_content=content,
                    filename=filename,
                )
            )
        except Exception:
            # 单个文件失败不影响同批次其他文件；内部细节只进日志。
            logger.exception("上传文件入库处理异常")
            failed_files.append(filename)

    if not uploaded and not failed_files:
        return error_json(f"上传失败，当前支持的格式为：{', '.join(sorted(SUPPORTED_EXTENSIONS))}")

    reset_retrieval_caches()
    # 入库后清空检索缓存，否则同一个问题可能继续命中旧知识库结果。
    return JSONResponse(
        {
            "status": "success",
            "message": "文件上传并入库完成",
            "stats": {
                "uploaded_files": [item["filename"] for item in uploaded],
                "document_count": sum(int(item.get("chunk_count") or 0) for item in uploaded),
                "failed_files": failed_files,
                "documents": uploaded,
            },
            "unsupported_files": unsupported_files,
        }
    )


@app.post("/reindex")
async def reindex_documents():
    """全量重建知识库，适合批量替换培养方案或学生手册后使用。

    与 `/api/knowledge-base/reindex` 一样走 `KnowledgeBaseService.reindex_all`：
    重建时按文档表登记的真实专业名覆盖向量切块元数据，并同步刷新知识图谱，
    避免部署入口重建后向量库与检索过滤口径不一致。
    """

    from app.services.knowledge_base_service import KnowledgeBaseService

    try:
        stats = await asyncio.to_thread(KnowledgeBaseService.reindex_all)
    except Exception:
        logger.exception("知识库重建异常")
        return error_json("知识库重建失败，请查看服务日志定位原因", status_code=500)

    reset_retrieval_caches()
    # 前端调试页读取 stats.document_count，这里补齐该字段以保持响应结构兼容。
    payload = {**stats, "document_count": stats.get("chunk_count", 0)}
    return JSONResponse({"status": "success", "message": "知识库已重建", "stats": payload})


@app.get("/health")
async def health_check():
    """健康检查端点，供 Docker/K8s 探针使用。

    返回 200 + 运行状态；当依赖服务不可用时可通过扩展此处做更细的存活/就绪判断。
    """

    return JSONResponse(
        {
            "status": "ok",
            "app": "Intelligent Academic Q&A System",
            "uptime_heuristic": "running",
        }
    )


def generate_cache_metrics(cache_stats: dict) -> str:
    """把各层检索缓存统计以 Prometheus 文本格式输出，拼接到 /metrics。"""

    lines = [
        "# HELP retrieval_cache_hits_total 检索缓存内存/磁盘命中总数。",
        "# TYPE retrieval_cache_hits_total counter",
        "# HELP retrieval_cache_misses_total 检索缓存未命中总数。",
        "# TYPE retrieval_cache_misses_total counter",
        "# HELP retrieval_cache_disk_hits_total 检索缓存磁盘命中总数。",
        "# TYPE retrieval_cache_disk_hits_total counter",
        "# HELP retrieval_cache_hit_rate 检索缓存命中率。",
        "# TYPE retrieval_cache_hit_rate gauge",
    ]
    for layer, stats in cache_stats.items():
        lines.append(f'retrieval_cache_hits_total{{layer="{layer}"}} {stats.get("hits", 0)}')
        lines.append(f'retrieval_cache_misses_total{{layer="{layer}"}} {stats.get("misses", 0)}')
        lines.append(
            f'retrieval_cache_disk_hits_total{{layer="{layer}"}} {stats.get("disk_hits", 0)}'
        )
        lines.append(f'retrieval_cache_hit_rate{{layer="{layer}"}} {stats.get("hit_rate", 0.0)}')
        lines.append(f'retrieval_cache_items{{layer="{layer}"}} {stats.get("memory_items", 0)}')
    return "\n".join(lines) + "\n"


@app.get("/metrics")
async def metrics():
    """Prometheus 指标端点（文本格式），供 prometheus 抓取。

    包含 app/monitoring/prometheus.py 的请求/LLM/检索/工具指标，
    以及本入口各层检索缓存的命中率统计。
    """

    body = (
        get_metrics() + b"\n" + generate_cache_metrics(get_retrieval_cache_stats()).encode("utf-8")
    )
    return Response(
        content=body,
        media_type=get_metrics_content_type(),
    )


@app.get("/system/cache/stats")
async def cache_stats():
    """查看各层缓存命中率，答辩时可用于说明性能优化。"""

    return JSONResponse({"status": "success", "cache_stats": get_retrieval_cache_stats()})


@app.post("/system/cache/clear")
async def clear_cache():
    """手动清空检索缓存，调试不同知识库或参数时使用。"""

    reset_retrieval_caches()
    return JSONResponse({"status": "success", "message": "检索分层缓存已清空"})


@app.get("/clear_history")
async def clear_history(conversation_id: int | None = None):
    # 不传会话 ID 时执行全量清空（用于全局重置）。
    if conversation_id is None:
        conversation_histories.clear()
        chat_history.clear()
        return {"status": "success", "message": "对话记忆已清空"}

    # 传入会话 ID 时只清理该会话。
    conversation_histories.pop(conversation_id, None)
    return {"status": "success", "message": f"会话 {conversation_id} 已清空"}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8089)
