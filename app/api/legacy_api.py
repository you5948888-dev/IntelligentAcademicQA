"""页面与服务/运维端点。

问答主链路（`/chat/stream`）已收敛到 `app/api/chat_api.py`，本模块只承载两类内容：
- 页面入口：`/`（问答页）、`/agentflow`（智能体页）、`/debug`（调试页）、`/admin/knowledge`（知识库管理）。
- 原 `app.py` 独有的运维端点：上传入库、全量重建、清空会话、原文溯源预览、检索缓存统计/清空、
  Prometheus `/metrics`。

实现刻意复用包内既有服务层，避免出现第二套并行逻辑：
- `/upload`、`/reindex` 走 `KnowledgeBaseService`（与 `/api/knowledge-base/*` 同一条入库/重建链路），
  扩展名校验复用 `knowledge_base_api.SUPPORTED_EXTENSIONS`。
- `/system/cache/*` 与 `/metrics` 复用 `retrieval.cache_manager` 的分层缓存统计。
- 会话清理复用 `app/memory/conversation_memory`。

HTTP 错误只返回通用业务文案，内部异常细节仅进日志。
"""

import asyncio
import os
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel

from ..core import get_logger
from ..monitoring.prometheus import get_metrics, get_metrics_content_type
from .knowledge_base_api import SUPPORTED_EXTENSIONS

logger = get_logger(__name__)

router = APIRouter(tags=["页面与运维"])

# app/api/legacy_api.py -> app/api -> app -> 仓库根
BASE_DIR = Path(__file__).resolve().parents[2]
TEMPLATE_DIR = BASE_DIR / "templates"

_NO_CACHE_HEADERS = {
    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
    "Pragma": "no-cache",
    "Expires": "0",
}


class SourcePreviewRequest(BaseModel):
    """原文溯源预览请求。"""

    file_path: str
    page: int | None = None
    source_file: str | None = None


def _error_json(message: str, status_code: int = 400) -> JSONResponse:
    """统一错误响应，只回通用业务文案。"""

    return JSONResponse(status_code=status_code, content={"status": "error", "message": message})


def _page(template_name: str) -> FileResponse:
    """返回带禁用缓存头的页面，保证演示时总是拿到最新模板。"""

    return FileResponse(str(TEMPLATE_DIR / template_name), headers=_NO_CACHE_HEADERS)


def _max_upload_bytes() -> int:
    """单文件上传大小上限（字节），运行时读环境变量，支持小数 MB。"""

    try:
        limit_mb = float(os.getenv("MAX_UPLOAD_SIZE_MB", "50"))
    except ValueError:
        limit_mb = 50.0
    return int(limit_mb * 1024 * 1024)


# ============================================================
# 页面入口
# ============================================================


@router.get("/", include_in_schema=False)
async def homepage() -> FileResponse:
    """问答主页面（普通用户入口）。"""

    return _page("chat_index.html")


@router.get("/agentflow", include_in_schema=False)
async def agentflow_page() -> FileResponse:
    """智能体风格问答页面。"""

    return _page("agentflow.html")


@router.get("/debug", include_in_schema=False)
async def debug_page() -> FileResponse:
    """调试页面：展示检索参数、候选片段与耗时。"""

    return _page("naive_index.html")


@router.get("/admin/knowledge", include_in_schema=False)
async def knowledge_admin_page() -> FileResponse:
    """知识库管理页面。"""

    return _page("knowledge_admin.html")


# ============================================================
# 知识库维护
# ============================================================


@router.post("/upload", summary="上传文档并增量入库")
async def upload_documents(files: list[UploadFile] = File(...)):
    """上传文档并增量写入向量库：格式/大小校验 -> 解析切块 -> 向量化入库 -> 清缓存。"""

    if not files:
        return _error_json("请至少上传一个文件")

    from indexing import ensure_directories

    from ..services.knowledge_base_service import KnowledgeBaseService

    ensure_directories()
    max_bytes = _max_upload_bytes()

    uploaded: list[dict] = []
    unsupported_files: list[str] = []
    failed_files: list[str] = []

    for upload in files:
        filename = upload.filename or "未命名文件"
        if Path(filename).suffix.lower() not in SUPPORTED_EXTENSIONS:
            unsupported_files.append(filename)
            continue

        # 分块读取并累计大小，超限立即中止，避免把超大文件读入内存。
        content = b""
        while True:
            chunk = upload.file.read(1024 * 1024)
            if not chunk:
                break
            content += chunk
            if max_bytes > 0 and len(content) > max_bytes:
                return _error_json(
                    f"文件 {filename} 超过大小限制（{max_bytes / (1024 * 1024):.1f}MB）",
                    status_code=413,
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
            # 单文件失败不影响同批次其他文件；内部细节只进日志。
            logger.exception("上传文件入库处理异常")
            failed_files.append(filename)

    if not uploaded and not failed_files:
        return _error_json(f"上传失败，当前支持的格式为：{', '.join(sorted(SUPPORTED_EXTENSIONS))}")

    _reset_retrieval_caches()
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


@router.post("/reindex", summary="全量重建知识库")
async def reindex_documents():
    """全量重建向量索引，适用于批量替换培养方案/学生手册后使用。"""

    from ..services.knowledge_base_service import KnowledgeBaseService

    try:
        stats = await asyncio.to_thread(KnowledgeBaseService.reindex_all)
    except Exception:
        logger.exception("知识库重建异常")
        return _error_json("知识库重建失败，请查看服务日志定位原因", status_code=500)

    _reset_retrieval_caches()
    # 前端调试页读取 stats.document_count，这里补齐以保持响应结构兼容。
    payload = {**stats, "document_count": stats.get("chunk_count", 0)}
    return JSONResponse({"status": "success", "message": "知识库已重建", "stats": payload})


# ============================================================
# 会话与溯源
# ============================================================


@router.get("/clear_history", summary="清空会话历史")
async def clear_history(conversation_id: int | None = None):
    """清空会话记忆；不传对话 ID 时执行全局清空。"""

    from ..memory.conversation_memory import conversation_memory

    if conversation_id is None:
        conversation_memory.clear_all()
        try:
            from rag_eval_cache import chat_history

            chat_history.clear()
        except Exception:
            logger.exception("清理全局问答历史异常")
        return {"status": "success", "message": "对话记忆已清空"}

    conversation_memory.clear_conversation(conversation_id)
    return {"status": "success", "message": f"会话 {conversation_id} 已清空"}


@router.post("/source/preview", summary="原文溯源预览")
async def source_preview(payload: SourcePreviewRequest):
    """根据检索结果中的文件路径与页码展示原文。"""

    try:
        from source_preview_service import load_source_preview_payload

        return JSONResponse(
            load_source_preview_payload(payload.file_path, payload.page, payload.source_file)
        )
    except HTTPException:
        # 路径越权/文件不存在等业务异常，按其状态码原样返回（文案不涉及内部实现）。
        raise
    except Exception:
        logger.exception("原文预览加载异常")
        return _error_json("原文预览加载失败，文件不存在或格式不支持", status_code=500)


# ============================================================
# 缓存与指标
# ============================================================


def _reset_retrieval_caches() -> None:
    """清空分层检索缓存，避免继续命中旧知识库结果。"""

    try:
        from retrieve import reset_retrieval_caches

        reset_retrieval_caches()
    except Exception:
        logger.exception("检索缓存重置异常")


def render_retrieval_cache_metrics(cache_stats: dict) -> str:
    """把各层检索缓存统计渲染为 Prometheus 文本，拼接到 `/metrics`。"""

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


@router.get("/system/cache/stats", summary="检索缓存统计")
async def cache_stats():
    """查看各层检索缓存命中率。"""

    from retrieve import get_retrieval_cache_stats

    return JSONResponse({"status": "success", "cache_stats": get_retrieval_cache_stats()})


@router.post("/system/cache/clear", summary="清空检索缓存")
async def clear_cache():
    """手动清空分层检索缓存，便于切换知识库/参数后立即生效。"""

    _reset_retrieval_caches()
    return JSONResponse({"status": "success", "message": "检索分层缓存已清空"})


@router.get("/metrics", summary="Prometheus 指标")
async def metrics():
    """Prometheus 文本格式指标，含请求/LLM/工具指标与各层检索缓存命中率。"""

    from retrieve import get_retrieval_cache_stats

    body = (
        get_metrics() + b"\n" + render_retrieval_cache_metrics(get_retrieval_cache_stats()).encode()
    )
    return Response(content=body, media_type=get_metrics_content_type())
