"""安全响应头中间件。

以纯 ASGI 方式实现（不使用 BaseHTTPMiddleware），只改写 `http.response.start`
的响应头、不缓冲响应体，因此不会破坏 `/chat/stream` 的 SSE 流式输出。

统一注入业界标准安全响应头，并透出请求关联 ID `X-Request-Id`（16 位十六进制，
每次请求唯一），供日志/异常排障使用。刻意不注入全局 Content-Security-Policy：
模板页含内联 `<style>`/`<script>` 与外链 CDN，全局 CSP 会破坏前端。
"""

import uuid

SECURITY_HEADERS = [
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"strict-origin-when-cross-origin"),
    (b"permissions-policy", b"camera=(), microphone=(), geolocation=()"),
    (b"cross-origin-opener-policy", b"same-origin"),
    (b"cross-origin-resource-policy", b"same-origin"),
    (b"x-permitted-cross-domain-policies", b"none"),
]


class SecurityHeadersMiddleware:
    """为所有 HTTP 响应补齐安全头与请求 ID。"""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        request_id = uuid.uuid4().hex[:16]
        # 供异常处理/日志读取（Starlette Request.state 读写的是 scope["state"]）。
        scope.setdefault("state", {})["request_id"] = request_id

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = message.setdefault("headers", [])
                # 去掉内层中间件写入的 x-request-id，换成当前请求的唯一 ID。
                kept = [(name, value) for name, value in headers if name.lower() != b"x-request-id"]
                kept.extend(SECURITY_HEADERS)
                kept.append((b"x-request-id", request_id.encode()))
                message["headers"] = kept
            await send(message)

        await self.app(scope, receive, send_with_headers)


def register_security_headers(app) -> None:
    """注册安全响应头中间件。"""

    app.add_middleware(SecurityHeadersMiddleware)
