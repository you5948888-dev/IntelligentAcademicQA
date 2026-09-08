"""部署运行入口（app.py）端点冒烟测试。

app.py 是实际部署入口（Dockerfile `CMD python app.py`），与 app/ 包（test_*.py 覆盖的对象）
并不是同一个对象，因此这里单独用 importlib 加载它，并对其关键端点做冒烟验证：
- `/` 聊天首页
- `/debug` 调试页
- `/health` 健康检查
- `/metrics` Prometheus 指标

说明：app.py 依赖 langchain/torch 等重型依赖。在未安装这些依赖的环境（如部分本地开发机）
本文件会整体 skip；CI 安装完整依赖后则会真正执行。
"""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
ENTRY = ROOT / "app.py"


def _load_entry():
    """将 app.py 加载为独立模块，避免与 app/ 包冲突。"""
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


def test_homepage():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]


def test_security_headers_injected():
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


def test_request_id_header_present():
    """每条请求响应都带 X-Request-Id，便于请求级日志关联与端到端排障。"""
    rid1 = client.get("/health").headers.get("x-request-id", "")
    rid2 = client.get("/health").headers.get("x-request-id", "")
    assert rid1 and len(rid1) == 16 and rid1.isalnum()  # uuid4().hex[:16]
    assert rid1 != rid2  # 两次请求应不同，能唯一关联


def test_debug_page():
    resp = client.get("/debug")
    assert resp.status_code == 200


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data.get("status") == "ok"


def test_metrics_endpoint():
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "text/plain" in resp.headers["content-type"]
    body = resp.text
    assert "# HELP" in body  # Prometheus 文本格式
    assert "retrieval_cache_hits_total" in body  # 检索缓存指标已并入
    assert "retrieval_cache_hit_rate" in body


def test_upload_rejects_oversized(monkeypatch):
    """上传文件超过大小上限应被拒绝（413），不落盘超大文件。"""
    # 将上限压到极小（约 1 字节），任意小内容即可触发，避免构造真实大文件。
    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "0.000001")
    resp = client.post(
        "/upload",
        files={"files": ("release.txt", b"oversized-payload", "text/plain")},
    )
    assert resp.status_code == 413, resp.status_code


def test_chat_stream_validation():
    """空问题被拒，说明核心问答入口已挂载并做输入校验。"""
    resp = client.post("/chat/stream", json={"query": "   ", "conversation_id": 1})
    assert resp.status_code == 400


def test_chat_stream_query_length_limit():
    """超长问题应被拒（400），防止超长输入耗尽检索/生成资源。"""
    resp = client.post("/chat/stream", json={"query": "长" * 513, "conversation_id": 1})
    assert resp.status_code == 400
    assert "512" in resp.text  # 错误信息包含长度上限说明


def test_system_cache_stats():
    resp = client.get("/system/cache/stats")
    assert resp.status_code == 200
    assert "cache_stats" in resp.json()


def test_session_history_bounded():
    """与会话历史被容量上限约束，防止长期运行内存无限增长。"""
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
