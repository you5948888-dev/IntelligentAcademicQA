"""app/api/model_api.py 模型管理API确定性单测。

直接 asyncio 调用端点函数，网络检测与模型配置管理器用桩注入。
"""

import asyncio

import pytest
from fastapi import HTTPException

from app.api import model_api
from app.api.model_api import SetDefaultRequest


class FakeModelConfig:
    """最小模型配置桩。"""

    def __init__(self, name: str, network: str):
        self.name = name
        self.network = network


class FakeManager:
    """模型配置管理器桩。"""

    def __init__(self):
        self.defaults = {"llm": "llm-a", "embedding": "emb-a"}
        self.llm_config = FakeModelConfig("通义千问", "public")
        self.embedding_config = FakeModelConfig("bge-zh", "public")

    def get_default(self, model_type: str):
        if model_type == "llm":
            return self.llm_config
        if model_type == "embedding":
            return self.embedding_config
        return None

    def list_models(self, model_type: str | None = None):
        return [
            {
                "type": "llm",
                "id": "llm-a",
                "name": "通义千问",
                "network": "public",
                "status": "active",
                "is_default": True,
            }
        ]

    def set_default(self, model_type: str, model_id: str) -> bool:
        if model_id in ("llm-a", "emb-a", "auto"):
            self.defaults[model_type] = model_id
            return True
        return False


@pytest.fixture
def patch_models(monkeypatch):
    """注入网络检测与模型配置桩。"""
    manager = FakeManager()
    monkeypatch.setattr(model_api, "get_network_type", lambda: "public")
    monkeypatch.setattr(model_api, "is_internal_available", lambda: False)
    monkeypatch.setattr(model_api, "model_config_manager", manager)
    return manager


class TestGetModelStatus:
    def test_public_network(self, patch_models):
        result = asyncio.run(model_api.get_model_status())
        assert result["status"] == "success"
        data = result["data"]
        assert data["network"] == {"type": "public", "internal_available": False}
        assert data["models"]["llm"]["id"] == "llm-a"
        assert data["models"]["llm"]["name"] == "通义千问"
        assert data["models"]["llm"]["network"] == "public"
        assert data["models"]["embedding"]["id"] == "emb-a"
        assert data["models"]["embedding"]["name"] == "bge-zh"

    def test_internal_network(self, patch_models, monkeypatch):
        monkeypatch.setattr(model_api, "get_network_type", lambda: "internal")
        monkeypatch.setattr(model_api, "is_internal_available", lambda: True)
        result = asyncio.run(model_api.get_model_status())
        assert result["data"]["network"]["type"] == "internal"
        assert result["data"]["network"]["internal_available"] is True


class TestListModels:
    def test_all_types(self, patch_models):
        result = asyncio.run(model_api.list_models())
        assert result["status"] == "success"
        assert result["data"][0]["id"] == "llm-a"
        assert result["data"][0]["is_default"] is True

    def test_filtered_by_type(self, patch_models):
        result = asyncio.run(model_api.list_models("llm"))
        assert result["status"] == "success"
        assert len(result["data"]) == 1


class TestSetDefault:
    def test_success(self, patch_models):
        result = asyncio.run(model_api.set_default("llm", SetDefaultRequest(model_id="llm-a")))
        assert result["status"] == "success"
        assert patch_models.defaults["llm"] == "llm-a"

    def test_missing_model_404(self, patch_models):
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(model_api.set_default("llm", SetDefaultRequest(model_id="no-such-model")))
        assert exc_info.value.status_code == 404


class TestDetectNetwork:
    def test_public(self, patch_models):
        result = asyncio.run(model_api.detect_network())
        assert result["data"] == {
            "network_type": "public",
            "internal_available": False,
        }

    def test_internal(self, patch_models, monkeypatch):
        monkeypatch.setattr(model_api, "get_network_type", lambda: "internal")
        monkeypatch.setattr(model_api, "is_internal_available", lambda: True)
        result = asyncio.run(model_api.detect_network())
        assert result["data"]["network_type"] == "internal"
        assert result["data"]["internal_available"] is True
