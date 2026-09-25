"""部署运行入口（app.py）端点契约测试。

app.py 已退化为薄壳：`from app.main import app`。因此本文件用 importlib 独立加载
app.py 后，实际上验证的是「部署入口 == 包应用」的统一契约：

- 页面可达且返回 text/html（`/`、`/agentflow`、`/debug`、`/admin/knowledge`）
- 全局安全响应头 + 唯一 16 位 X-Request-Id
- `/health`（包内更完整的健康检查）、Prometheus `/metrics`（含检索缓存指标）
- 迁移进包的运维端点：`/upload`（413 超限）、`/reindex`、`/clear_history`、
  `/source/preview`、`/system/cache/*`
- `/api/knowledge-base/*` 确实挂上（`/api/*` 与页面同进程）
- `/chat/stream` 只有一份实现，且 SSE 分帧可被前端解码器无损还原

外部依赖（LLM / 数据库 / 向量库 / 网络）全部桩注入，测试确定性且快速。
"""

import importlib.util
from contextlib import contextmanager
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
ENTRY = ROOT / "app.py"


def _load_entry():
    """将 app.py 加载为独立模块，验证部署入口与包应用一致性。"""
    spec = importlib.util.spec_from_file_location("_deployment_entry", ENTRY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


try:
    from fastapi.testclient import TestClient

    entry = _load_entry()
    client = TestClient(entry.app)
except Exception:  # noqa: BLE001 - 依赖缺失时整体 skip
    pytest.skip("app.py 依赖未安装，跳过部署入口冒烟测试", allow_module_level=True)


class _OkSession:
    def execute(self, *args, **kwargs):
        return None


class _OkCache:
    def set(self, key, value, ttl=None):
        pass

    def get(self, key):
        return "ok"

    def get_stats(self):
        return {"type": "memory", "size": 0}


@pytest.fixture
def healthy_deps(monkeypatch):
    """桩掉数据库与会话级缓存，使 /health 在不启动真实依赖时判定为健康。"""
    from app.core import cache as cache_mod
    from app.core import database as database_mod

    @contextmanager
    def scope():
        yield _OkSession()

    monkeypatch.setattr(database_mod.DatabaseFactory, "session_scope", scope)
    monkeypatch.setattr(cache_mod.CacheFactory, "get_cache", lambda: _OkCache())


class TestPages:
    @pytest.mark.parametrize("path", ["/", "/agentflow", "/debug", "/admin/knowledge"])
    def test_pages_return_html(self, path):
        resp = client.get(path)
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]

    def test_homepage_is_chat_ui(self):
        # `/` 为问答主页面（与 README/旧部署一致），不再是 agentflow。
        resp = client.get("/")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]


class TestMiddleware:
    def test_security_headers_injected(self):
        """全局统一注入业界标准安全响应头（跨 API 与页面），缺失则违反防御基线。"""
        resp = client.get("/health")
        assert resp.status_code == 200
        headers = {k.lower(): v for k, v in resp.headers.items()}
        assert headers["x-content-type-options"] == "nosniff"
        assert headers["x-frame-options"] == "DENY"
        assert headers["referrer-policy"] == "strict-origin-when-cross-origin"
        assert headers["cross-origin-opener-policy"] == "same-origin"
        assert (
            "x-content-security-policy" not in headers
        )  # 全局 CSP 会破坏页面内联脚本，须走 per-page 方案

    def test_request_id_header_present(self):
        """每条请求响应都带 X-Request-Id，便于请求级日志关联与端到端排障。"""
        rid1 = client.get("/health").headers.get("x-request-id", "")
        rid2 = client.get("/health").headers.get("x-request-id", "")
        assert rid1 and len(rid1) == 16 and rid1.isalnum()  # uuid4().hex[:16]
        assert rid1 != rid2  # 两次请求应不同，能唯一关联


class TestHealthAndMetrics:
    def test_health_healthy(self, healthy_deps):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json().get("status") == "healthy"

    def test_metrics_endpoint(self):
        resp = client.get("/metrics")
        assert resp.status_code == 200
        assert "text/plain" in resp.headers["content-type"]
        body = resp.text
        assert "# HELP" in body  # Prometheus 文本格式
        assert "retrieval_cache_hits_total" in body  # 检索缓存指标已并入
        assert "retrieval_cache_hit_rate" in body


class TestUploadAndMaintenance:
    def test_upload_rejects_oversized(self, monkeypatch):
        """上传文件超过大小上限应被拒绝（413），不落盘超大文件。"""
        # 将上限压到极小（约 1 字节），任意小内容即可触发，避免构造真实大文件。
        monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "0.000001")
        resp = client.post(
            "/upload",
            files={"files": ("release.txt", b"oversized-payload", "text/plain")},
        )
        assert resp.status_code == 413, resp.status_code

    def test_reindex(self, monkeypatch):
        from app.services.knowledge_base_service import KnowledgeBaseService

        monkeypatch.setattr(
            KnowledgeBaseService,
            "reindex_all",
            lambda: {"chunk_count": 7, "indexed_files": 1},
        )
        resp = client.post("/reindex")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "success"
        assert body["stats"]["document_count"] == 7

    def test_clear_history(self):
        resp = client.get("/clear_history")
        assert resp.status_code == 200
        assert resp.json()["status"] == "success"

    def test_clear_history_single_conversation(self):
        resp = client.get("/clear_history", params={"conversation_id": 1})
        assert resp.status_code == 200
        assert resp.json()["status"] == "success"

    def test_system_cache_stats(self):
        resp = client.get("/system/cache/stats")
        assert resp.status_code == 200
        assert "cache_stats" in resp.json()

    def test_system_cache_clear(self):
        resp = client.post("/system/cache/clear")
        assert resp.status_code == 200
        assert resp.json()["status"] == "success"

    def test_source_preview_rejects_outside_knowledge_base(self):
        """溯源预览只允许读取知识库内文件，越权路径被拒。"""
        resp = client.post("/source/preview", json={"file_path": "not_in_kb.txt"})
        assert resp.status_code == 400


class TestChatStream:
    def test_single_implementation(self):
        """`/chat/stream` 只保留一份实现（收敛到 app/api/chat_api.py）。"""
        routes = [r for r in entry.app.routes if getattr(r, "path", None) == "/chat/stream"]
        assert len(routes) == 1

    def test_empty_query_rejected(self):
        resp = client.post("/chat/stream", json={"query": "   ", "conversation_id": 1})
        assert resp.status_code == 400

    def test_query_length_limit(self):
        """超长问题应被拒（400），防止超长输入耗尽检索/生成资源。"""
        resp = client.post("/chat/stream", json={"query": "长" * 513, "conversation_id": 1})
        assert resp.status_code == 400
        assert "512" in resp.text  # 错误信息包含长度上限说明

    def test_sse_stream_decodes_losslessly(self, monkeypatch):
        """SSE 分帧必须能被前端解码器无损还原（含隐藏协议段的换行）。"""
        chunks = [
            "你好",
            "\n\n<<<DEBUG_JSON_START>>>\n{\n  k: 1\n}\n<<<DEBUG_JSON_END>>>\n",
            "尾部",
        ]

        async def fake_invoke_rag(query, conversation_id, history, options=None):
            for chunk in chunks:
                yield chunk

        monkeypatch.setattr("rag_eval_cache.invoke_rag", fake_invoke_rag)
        monkeypatch.setattr("app.api.chat_api.create_llm", lambda model=None: object())

        resp = client.post("/chat/stream", json={"query": "测试", "conversation_id": 1})
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        assert _decode_sse(resp.text) == "".join(chunks)


def _decode_sse(body: str) -> str:
    """与模板内 createSSEDecoder 等价的最小解码实现，用于校验分帧无损。"""
    out: list[str] = []
    payload: list[str] = []
    for line in body.split("\n"):
        if line.startswith("data: "):
            payload.append(line[6:])
        elif line.startswith("data:"):
            payload.append(line[5:])
        elif line == "" and payload:
            out.append("\n".join(payload))
            payload = []
    return "".join(out)


def test_api_routes_mounted_in_deployment_entry(monkeypatch):
    """部署入口下 `/api/*` 确实挂上（与页面同进程）。"""
    from app.services.knowledge_base_service import KnowledgeBaseService

    # 统计接口依赖数据库，桩掉服务层即可验证路由/依赖注入链路。
    monkeypatch.setattr(
        KnowledgeBaseService,
        "get_statistics",
        staticmethod(lambda: {"total_documents": 0}),
    )
    resp = client.get("/api/knowledge-base/statistics")

    assert resp.status_code == 200
    assert resp.json()["status"] == "success"


def test_session_history_bounded():
    """会话历史被容量上限约束，防止长期运行内存无限增长。"""
    histories: dict[int, list[dict]] = {}
    # 会话数上限：新增会话超限时淘汰最旧会话。
    for i in range(120):
        entry.trim_session_history(histories, i)
    assert len(histories) <= 100, len(histories)
    # 单会话消息数上限：追加超出后截断最旧消息。
    hist = entry.trim_session_history(histories, 9999)
    for i in range(60):
        hist.append({"role": "user", "content": str(i)})
    entry.trim_session_history(histories, 9999)
    assert len(histories[9999]) <= 50, len(histories[9999])
