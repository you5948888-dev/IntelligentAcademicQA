"""app/models/network_detector.py 网络检测与模型自动选择确定性单测。

不发起真实网络请求：通过 monkeypatch 模拟 httpx 与配置环境变量。
"""

import sys
import types

import httpx

from app.models.network_detector import (
    ModelSelector,
    NetworkDetector,
    get_network_type,
    is_internal_available,
    select_model,
)


class TestGetInternalApiBase:
    def test_default_empty(self, monkeypatch):
        monkeypatch.delenv("INTERNAL_API_BASE", raising=False)
        assert NetworkDetector.get_internal_api_base() == ""

    def test_read_env(self, monkeypatch):
        monkeypatch.setenv("INTERNAL_API_BASE", "http://10.0.0.1:8080")
        assert NetworkDetector.get_internal_api_base() == "http://10.0.0.1:8080"


class TestIsInternalAvailable:
    def test_no_api_base(self, monkeypatch):
        monkeypatch.delenv("INTERNAL_API_BASE", raising=False)
        assert NetworkDetector.is_internal_available(timeout=1.0) is False

    def test_available_200(self, monkeypatch):
        monkeypatch.setenv("INTERNAL_API_BASE", "http://10.0.0.1:8080")

        class _Resp:
            status_code = 200

        def fake_get(url, timeout):
            assert url == "http://10.0.0.1:8080/v1/models"
            assert timeout == 2.5
            return _Resp()

        monkeypatch.setattr(httpx, "get", fake_get)
        assert NetworkDetector.is_internal_available(timeout=2.5) is True

    def test_not_available_non_200(self, monkeypatch):
        monkeypatch.setenv("INTERNAL_API_BASE", "http://10.0.0.1:8080")

        class _Resp:
            status_code = 503

        monkeypatch.setattr(httpx, "get", lambda url, timeout: _Resp())
        assert NetworkDetector.is_internal_available(timeout=1.0) is False

    def test_network_error(self, monkeypatch):
        monkeypatch.setenv("INTERNAL_API_BASE", "http://10.0.0.1:8080")

        def raise_error(url, timeout):
            raise httpx.ConnectError("connection refused")

        monkeypatch.setattr(httpx, "get", raise_error)
        assert NetworkDetector.is_internal_available(timeout=1.0) is False


class TestGetNetworkType:
    def test_internal(self, monkeypatch):
        monkeypatch.setenv("INTERNAL_API_BASE", "http://10.0.0.1:8080")
        monkeypatch.setattr(
            httpx, "get", lambda url, timeout: type("R", (), {"status_code": 200})()
        )
        assert NetworkDetector.get_network_type() == "internal"

    def test_public(self, monkeypatch):
        monkeypatch.delenv("INTERNAL_API_BASE", raising=False)
        assert NetworkDetector.get_network_type() == "public"


class TestModelSelectorSelectModel:
    def test_force_model_uses_public_default(self):
        network, model = ModelSelector.select_model("llm", force_model="gpt-4o")
        assert network == "public"
        assert model == "gpt-4o"

    def test_force_model_with_network(self):
        network, model = ModelSelector.select_model(
            "embedding", force_network="internal", force_model="custom-emb"
        )
        assert network == "internal"
        assert model == "custom-emb"

    def test_force_network_internal(self):
        network, model = ModelSelector.select_model("llm", force_network="internal")
        assert network == "internal"
        assert model == "qwen3-32b"

    def test_force_network_public(self):
        network, model = ModelSelector.select_model("embedding", force_network="public")
        assert network == "public"
        assert model == "bge-local"

    def test_auto_public(self, monkeypatch):
        monkeypatch.delenv("INTERNAL_API_BASE", raising=False)
        network, model = ModelSelector.select_model("llm")
        assert network == "public"
        assert model == "deepseek-chat"

    def test_auto_internal(self, monkeypatch):
        monkeypatch.setenv("INTERNAL_API_BASE", "http://10.0.0.1:8080")
        monkeypatch.setattr(
            httpx, "get", lambda url, timeout: type("R", (), {"status_code": 200})()
        )
        network, model = ModelSelector.select_model("reranker")
        assert network == "internal"
        assert model == "bge-reranker"


class TestGetPreferredModel:
    def test_default_not_auto(self, monkeypatch):
        stub = types.ModuleType("app.models.config_manager")
        stub.model_config_manager = types.SimpleNamespace(defaults={"llm": "qwen-max"})
        monkeypatch.setitem(sys.modules, "app.models.config_manager", stub)
        assert ModelSelector.get_preferred_model("llm") == "qwen-max"

    def test_default_auto_falls_back(self, monkeypatch):
        stub = types.ModuleType("app.models.config_manager")
        stub.model_config_manager = types.SimpleNamespace(defaults={"llm": "auto"})
        monkeypatch.setitem(sys.modules, "app.models.config_manager", stub)
        monkeypatch.delenv("INTERNAL_API_BASE", raising=False)
        assert ModelSelector.get_preferred_model("llm") == "deepseek-chat"


class TestConvenienceFunctions:
    def test_get_network_type(self, monkeypatch):
        monkeypatch.delenv("INTERNAL_API_BASE", raising=False)
        assert get_network_type() == "public"

    def test_is_internal_available(self, monkeypatch):
        monkeypatch.delenv("INTERNAL_API_BASE", raising=False)
        assert is_internal_available() is False

    def test_select_model(self, monkeypatch):
        monkeypatch.delenv("INTERNAL_API_BASE", raising=False)
        assert select_model("llm") == "deepseek-chat"
