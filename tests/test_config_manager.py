"""app/models/config_manager.py 模型配置管理器确定性单测。

覆盖：YAML 加载、环境变量覆盖、默认配置兜底、自动选择、任务映射、模型列表、默认切换。
"""

import sys
import types

import pytest

from app.models.config_manager import (
    ModelConfig,
    ModelConfigManager,
    ModelStatus,
    get_default_model,
    get_model_config,
    get_model_for_task,
    model_config_manager,
)

# ------------------------------------------------------------
# 测试用 YAML 配置
# ------------------------------------------------------------
FULL_YAML = """
llm:
  default: qwen-turbo
  auto_priority:
    internal: qwen3-32b
    public: deepseek-chat
  models:
    qwen-turbo:
      name: 通义千问Turbo
      provider: tongyi
      model: qwen-turbo
      env_key: TONGYI_API_KEY
      api_base: https://dashscope.example.com
      max_tokens: 2048
      temperature: 0.3
    deepseek-chat:
      name: DeepSeek
      provider: deepseek
      model: deepseek-chat
      env_key: DEEPSEEK_API_KEY
      api_base_env: DEEPSEEK_API_BASE
      network: public
    qwen3-32b:
      name: Qwen3-32B
      provider: openai_compatible
      model: qwen3-32b
      network: internal

embedding:
  default: auto
  auto_priority:
    internal: bgem3
    public: bge-local
  models:
    bgem3:
      name: BGE-M3
      model: bgem3
      dimension: 1024
    bge-local:
      name: BGE-Local
      model: bge-local
      dimension: 768

multimodal:
  default: auto
  models:
    qwen-vl:
      name: 通义千问VL
      model: qwen-vl-plus

reranker:
  default: auto
  models:
    bge-reranker:
      name: BGE-Reranker
      model: bge-reranker

task_mapping:
  chat:
    model: qwen-turbo
    max_tokens: 1024
    temperature: 0.1
  summarize:
    max_tokens: 512
"""


@pytest.fixture
def fresh_manager():
    """构造全新的 ModelConfigManager 实例（绕过模块级单例的状态污染）。"""
    old = ModelConfigManager._instance
    ModelConfigManager._instance = None
    try:
        yield ModelConfigManager()
    finally:
        ModelConfigManager._instance = old


def _patch_network(monkeypatch, available: bool):
    """以 sys.modules 桩替换 network_detector，控制 _auto_select_model 的内网判断。"""
    stub = types.ModuleType("app.models.network_detector")
    stub.is_internal_available = lambda: available
    monkeypatch.setitem(sys.modules, "app.models.network_detector", stub)


def _write_yaml(tmp_path, content: str):
    p = tmp_path / "models.yaml"
    p.write_text(content, encoding="utf-8")
    return str(p)


class TestLoadConfig:
    def test_load_full_config(self, tmp_path, fresh_manager, monkeypatch):
        monkeypatch.delenv("TONGYI_API_KEY", raising=False)
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        monkeypatch.delenv("DEEPSEEK_API_BASE", raising=False)
        mgr = fresh_manager
        mgr._load_config(_write_yaml(tmp_path, FULL_YAML))

        assert mgr.defaults["llm"] == "qwen-turbo"
        assert mgr.defaults["embedding"] == "auto"

        cfg = mgr.configs["llm"]["qwen-turbo"]
        assert cfg.name == "通义千问Turbo"
        assert cfg.provider == "tongyi"
        assert cfg.model == "qwen-turbo"
        assert cfg.max_tokens == 2048
        assert cfg.temperature == 0.3
        assert cfg.status == ModelStatus.ACTIVE

        assert mgr.configs["llm"]["deepseek-chat"].network == "public"
        assert mgr.configs["embedding"]["bgem3"].dimension == 1024
        assert mgr.configs["multimodal"]["qwen-vl"].provider == "openai_compatible"
        assert mgr.task_mapping["chat"]["model"] == "qwen-turbo"

    def test_env_api_key_and_base(self, tmp_path, fresh_manager, monkeypatch):
        monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-secret-key")
        monkeypatch.setenv("DEEPSEEK_API_BASE", "http://deepseek.local")
        monkeypatch.delenv("TONGYI_API_KEY", raising=False)
        mgr = fresh_manager
        mgr._load_config(_write_yaml(tmp_path, FULL_YAML))

        assert mgr.configs["llm"]["deepseek-chat"].api_key == "sk-secret-key"
        assert mgr.configs["llm"]["deepseek-chat"].api_base == "http://deepseek.local"

    def test_missing_file_falls_back_default(self, tmp_path, fresh_manager):
        mgr = fresh_manager
        mgr._load_config(str(tmp_path / "not-exist.yaml"))
        assert mgr.defaults["llm"] == "default"
        assert mgr.configs["llm"]["default"].model == "qwen-turbo"

    def test_default_config_uses_env_key(self, tmp_path, fresh_manager, monkeypatch):
        monkeypatch.setenv("TONGYI_API_KEY", "sk-default-key")
        mgr = fresh_manager
        mgr._load_config(str(tmp_path / "not-exist.yaml"))
        assert mgr.configs["llm"]["default"].api_key == "sk-default-key"


class TestGetConfig:
    def test_get_by_id(self, tmp_path, fresh_manager, monkeypatch):
        monkeypatch.delenv("TONGYI_API_KEY", raising=False)
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        monkeypatch.delenv("DEEPSEEK_API_BASE", raising=False)
        mgr = fresh_manager
        mgr._load_config(_write_yaml(tmp_path, FULL_YAML))
        assert mgr.get_config("llm", "qwen-turbo").model == "qwen-turbo"
        assert mgr.get_config("llm", "nope") is None

    def test_auto_select_public(self, tmp_path, fresh_manager, monkeypatch):
        monkeypatch.delenv("TONGYI_API_KEY", raising=False)
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        monkeypatch.delenv("DEEPSEEK_API_BASE", raising=False)
        _patch_network(monkeypatch, False)
        mgr = fresh_manager
        mgr._load_config(_write_yaml(tmp_path, FULL_YAML))
        cfg = mgr.get_config("llm")  # model_id=None -> auto
        assert cfg is not None and cfg.model == "deepseek-chat"

    def test_auto_select_internal(self, tmp_path, fresh_manager, monkeypatch):
        monkeypatch.delenv("TONGYI_API_KEY", raising=False)
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        monkeypatch.delenv("DEEPSEEK_API_BASE", raising=False)
        _patch_network(monkeypatch, True)
        mgr = fresh_manager
        mgr._load_config(_write_yaml(tmp_path, FULL_YAML))
        cfg = mgr.get_config("llm", "auto")
        assert cfg is not None and cfg.model == "qwen3-32b"

    def test_auto_no_priority_returns_none(self, fresh_manager, monkeypatch):
        _patch_network(monkeypatch, True)
        mgr = fresh_manager
        mgr._initialized = True
        mgr.configs["llm"] = {}
        mgr.auto_priority = {"llm": {}}
        assert mgr.get_config("llm") is None


class TestDefaultAndTasks:
    def _loaded(self, tmp_path, fresh_manager, monkeypatch):
        monkeypatch.delenv("TONGYI_API_KEY", raising=False)
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        monkeypatch.delenv("DEEPSEEK_API_BASE", raising=False)
        mgr = fresh_manager
        mgr._load_config(_write_yaml(tmp_path, FULL_YAML))
        return mgr

    def test_get_default(self, tmp_path, fresh_manager, monkeypatch):
        mgr = self._loaded(tmp_path, fresh_manager, monkeypatch)
        assert mgr.get_default("llm").model == "qwen-turbo"

    def test_get_task_config_unknown(self, tmp_path, fresh_manager, monkeypatch):
        mgr = self._loaded(tmp_path, fresh_manager, monkeypatch)
        assert mgr.get_task_config("not-a-task") == {}

    def test_get_model_for_task_explicit(self, tmp_path, fresh_manager, monkeypatch):
        mgr = self._loaded(tmp_path, fresh_manager, monkeypatch)
        cfg, params = mgr.get_model_for_task("chat")
        assert cfg.model == "qwen-turbo"
        assert params == {"max_tokens": 1024, "temperature": 0.1}

    def test_get_model_for_task_fallback(self, tmp_path, fresh_manager, monkeypatch):
        mgr = self._loaded(tmp_path, fresh_manager, monkeypatch)
        cfg, params = mgr.get_model_for_task("summarize")
        assert cfg.model == "qwen-turbo"  # 默认 llm
        assert params["max_tokens"] == 512


class TestListAndSetDefault:
    def _loaded(self, tmp_path, fresh_manager, monkeypatch):
        monkeypatch.delenv("TONGYI_API_KEY", raising=False)
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        monkeypatch.delenv("DEEPSEEK_API_BASE", raising=False)
        mgr = fresh_manager
        mgr._load_config(_write_yaml(tmp_path, FULL_YAML))
        return mgr

    def test_list_models_all(self, tmp_path, fresh_manager, monkeypatch):
        mgr = self._loaded(tmp_path, fresh_manager, monkeypatch)
        items = mgr.list_models()
        types = {i["type"] for i in items}
        assert types == {"llm", "embedding", "multimodal", "reranker"}

    def test_list_models_filter_type_and_default(self, tmp_path, fresh_manager, monkeypatch):
        mgr = self._loaded(tmp_path, fresh_manager, monkeypatch)
        items = mgr.list_models(model_type="llm")
        assert all(i["type"] == "llm" for i in items)
        default_item = next(i for i in items if i["is_default"])
        assert default_item["id"] == "qwen-turbo"

    def test_list_models_inactive_filtered(self, tmp_path, fresh_manager, monkeypatch):
        monkeypatch.delenv("TONGYI_API_KEY", raising=False)
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        monkeypatch.delenv("DEEPSEEK_API_BASE", raising=False)
        mgr = fresh_manager
        mgr.configs["llm"]["dead"] = ModelConfig(
            name="dead", provider="x", model="x", status=ModelStatus.INACTIVE
        )
        ids = {i["id"] for i in mgr.list_models(model_type="llm")}
        assert "dead" not in ids
        ids_all = {i["id"] for i in mgr.list_models(model_type="llm", active_only=False)}
        assert "dead" in ids_all

    def test_set_default_success(self, tmp_path, fresh_manager, monkeypatch):
        mgr = self._loaded(tmp_path, fresh_manager, monkeypatch)
        assert mgr.set_default("llm", "deepseek-chat") is True
        assert mgr.defaults["llm"] == "deepseek-chat"

    def test_set_default_auto(self, tmp_path, fresh_manager, monkeypatch):
        mgr = self._loaded(tmp_path, fresh_manager, monkeypatch)
        assert mgr.set_default("embedding", "auto") is True
        assert mgr.defaults["embedding"] == "auto"

    def test_set_default_unknown_fails(self, tmp_path, fresh_manager, monkeypatch):
        mgr = self._loaded(tmp_path, fresh_manager, monkeypatch)
        assert mgr.set_default("llm", "nope") is False
        assert mgr.defaults["llm"] == "qwen-turbo"


class TestConvenienceFunctions:
    def test_get_model_config(self):
        cfg = get_model_config("llm", "default")
        assert cfg is None or isinstance(cfg, ModelConfig)

    def test_get_default_model(self):
        cfg = get_default_model("llm")
        assert cfg is None or isinstance(cfg, ModelConfig)

    def test_get_model_for_task(self):
        cfg, params = get_model_for_task("unknown-task")
        assert isinstance(params, dict)
        assert isinstance(cfg, (ModelConfig, type(None)))


class TestModuleSingleton:
    def test_singleton_behavior(self):
        assert model_config_manager is ModelConfigManager._instance
