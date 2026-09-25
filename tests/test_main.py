"""app/main.py 应用入口确定性单测。

模块级导入即执行 create_app()；lifespan 用桩注入数据库/缓存/工具注册。
页面路由（index/knowledge_admin）是 create_app 内局部函数，从路由表取端点。
"""

import asyncio
import runpy

import pytest
from fastapi import FastAPI
from fastapi.responses import FileResponse

import app.main as main


class TestAppFactory:
    def test_module_app_instance(self):
        assert isinstance(main.app, FastAPI)
        assert main.app.title == "AgentFlow - AI问答系统"

    def test_create_app_registers_routes(self):
        app = main.create_app()
        paths = {r.path for r in app.routes}
        assert "/" in paths
        assert "/admin/knowledge" in paths
        assert "/health" in paths
        assert "/metrics" in paths
        assert "/api/models/status" in paths
        assert "/api/models/network" in paths
        assert "/api/profile/options/all" in paths
        assert "/api/knowledge-base/scan" in paths
        assert "/api/knowledge-graph/overview" in paths

    def test_create_app_cors_wildcard(self):
        app = main.create_app()
        cors = [m for m in app.user_middleware if m.cls.__name__ == "CORSMiddleware"]
        assert cors
        options = cors[0].kwargs
        assert options["allow_origins"] == ["*"]
        assert options["allow_credentials"] is False

    def test_create_app_cors_from_string(self, monkeypatch):
        monkeypatch.setattr(
            main,
            "get_config",
            lambda key, default=None: (
                "https://a.com, https://b.com"
                if key == "server.cors_origins"
                else main.get_config(key, default)
            ),
        )
        app = main.create_app()
        cors = [m for m in app.user_middleware if m.cls.__name__ == "CORSMiddleware"]
        options = cors[0].kwargs
        assert options["allow_origins"] == ["https://a.com", "https://b.com"]
        assert options["allow_credentials"] is True


def _page_handler(app: FastAPI, path: str):
    """从路由表中取出页面处理函数（index/knowledge_admin 为 create_app 内局部函数）。"""
    for route in app.routes:
        if getattr(route, "path", None) == path:
            return route.endpoint
    raise AssertionError(f"route {path} not found")


class TestPageRoutes:
    def test_index(self):
        handler = _page_handler(main.app, "/")
        resp = asyncio.run(handler())
        assert isinstance(resp, FileResponse)
        assert resp.path.endswith("chat_index.html")

    def test_agentflow(self):
        handler = _page_handler(main.app, "/agentflow")
        resp = asyncio.run(handler())
        assert isinstance(resp, FileResponse)
        assert resp.path.endswith("agentflow.html")

    def test_knowledge_admin(self):
        handler = _page_handler(main.app, "/admin/knowledge")
        resp = asyncio.run(handler())
        assert isinstance(resp, FileResponse)
        assert resp.path.endswith("knowledge_admin.html")


@pytest.fixture
def mock_components(monkeypatch):
    """桩掉数据库/缓存/工具注册，仅测生命周期逻辑。"""
    monkeypatch.setattr(main.DatabaseFactory, "initialize", lambda *a, **k: None)
    monkeypatch.setattr(main.DatabaseFactory, "create_tables", lambda: None)
    monkeypatch.setattr(main.DatabaseFactory, "close", lambda: None)
    monkeypatch.setattr(main.CacheFactory, "get_cache", lambda: None)
    monkeypatch.setattr(main.CacheFactory, "reset", lambda: None)
    monkeypatch.setattr(main, "register_builtin_tools", lambda: None)


class TestLifespan:
    def test_startup_shutdown(self, mock_components, monkeypatch):
        from app.services import scanner_service

        monkeypatch.setattr(scanner_service, "scan_knowledge_base", lambda: {"total_files": 0})

        async def run():
            async with main.lifespan(FastAPI()):
                pass

        asyncio.run(run())

    def test_scan_failure_tolerated(self, mock_components, monkeypatch):
        from app.services import scanner_service

        def boom():
            raise RuntimeError("扫描失败")

        monkeypatch.setattr(scanner_service, "scan_knowledge_base", boom)

        async def run():
            async with main.lifespan(FastAPI()):
                pass

        asyncio.run(run())


class TestMainBlock:
    @pytest.mark.filterwarnings("ignore:'app.main' found in sys.modules:RuntimeWarning")
    def test_main_runs_uvicorn(self, monkeypatch):
        import uvicorn

        captured = []
        monkeypatch.setattr(uvicorn, "run", lambda *a, **kw: captured.append((a, kw)))
        runpy.run_module("app.main", run_name="__main__")
        assert captured
        args, kwargs = captured[0]
        # 非 reload 模式直接传 FastAPI 实例，避免 uvicorn 二次导入 app.main
        assert isinstance(args[0], FastAPI)
        assert kwargs["host"] == "127.0.0.1"
        assert kwargs["port"] == 8089
        assert "reload" not in kwargs
