"""core/config.py 配置工厂（YAML加载、环境变量覆盖、嵌套访问、重载）确定性单测。"""

import pytest

from app.core.config import ConfigFactory, get_config, get_config_section


@pytest.fixture
def reset_singleton():
    """重置 ConfigFactory 单例，避免测试间状态污染。"""
    ConfigFactory._instance = None
    ConfigFactory._config = {}
    ConfigFactory._config_path = None
    yield
    ConfigFactory._instance = None
    ConfigFactory._config = {}
    ConfigFactory._config_path = None


def _write_yaml(tmp_path, content: str):
    p = tmp_path / "config.yaml"
    p.write_text(content, encoding="utf-8")
    return p


class TestLoadYaml:
    def test_load_yaml_simple(self, tmp_path, reset_singleton):
        p = _write_yaml(tmp_path, "llm:\n  provider: openai\n  model: gpt-4\n")
        cfg = ConfigFactory.load(str(p), env_file="nonexist.env", override_env=False)
        assert cfg.get("llm.provider") == "openai"
        assert cfg.get("llm.model") == "gpt-4"

    def test_load_missing_file_returns_empty(self, tmp_path, reset_singleton):
        cfg = ConfigFactory.load(
            str(tmp_path / "nope.yaml"), env_file="nonexist.env", override_env=False
        )
        assert cfg.to_dict() == {}

    def test_env_file_loaded(self, tmp_path, reset_singleton, monkeypatch):
        # 存在 .env 时 load_dotenv 被调用不报错，配置仍为空
        envp = tmp_path / ".env"
        envp.write_text("KEY=value\n", encoding="utf-8")
        cfg = ConfigFactory.load(
            str(tmp_path / "nope.yaml"), env_file=str(envp), override_env=False
        )
        assert cfg.to_dict() == {}


class TestEnvOverride:
    def test_llm_override(self, tmp_path, reset_singleton, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "qwen")
        monkeypatch.setenv("LLM_MODEL", "qwen-max")
        monkeypatch.delenv("AUTH_SECRET_KEY", raising=False)
        monkeypatch.delenv("AUTH_EXPIRE_MINUTES", raising=False)
        # 保留 HOST/PORT/DATABASE_URL 为空，避免与既有配置冲突
        cfg = ConfigFactory.load(str(tmp_path / "nope.yaml"), env_file="nonexist.env")
        assert cfg.get("llm.provider") == "qwen"
        assert cfg.get("llm.model") == "qwen-max"

    def test_port_and_database_override(self, tmp_path, reset_singleton, monkeypatch):
        monkeypatch.setenv("HOST", "0.0.0.0")
        monkeypatch.setenv("PORT", "9999")
        monkeypatch.setenv("DATABASE_URL", "postgres://u:p@h:5432/db")
        cfg = ConfigFactory.load(str(tmp_path / "nope.yaml"), env_file="nonexist.env")
        assert cfg.get("server.host") == "0.0.0.0"
        assert cfg.get("server.port") == 9999
        assert cfg.get("database.url") == "postgres://u:p@h:5432/db"

    def test_cors_origins_parsing(self, tmp_path, reset_singleton, monkeypatch):
        monkeypatch.setenv("CORS_ORIGINS", "http://a.com, http://b.com ,")
        cfg = ConfigFactory.load(str(tmp_path / "nope.yaml"), env_file="nonexist.env")
        origins = cfg.get("server.cors_origins")
        assert origins == ["http://a.com", "http://b.com"]

    def test_tongyi_overrides_api_key(self, tmp_path, reset_singleton, monkeypatch):
        monkeypatch.setenv("TONGYI_API_KEY", "tk-123")
        cfg = ConfigFactory.load(str(tmp_path / "nope.yaml"), env_file="nonexist.env")
        assert cfg.get("llm.api_key") == "tk-123"


class TestGetSet:
    def test_get_nested_default(self, reset_singleton):
        cfg = ConfigFactory()
        cfg.set("a.b.c", 1)
        assert cfg.get("a.b.c") == 1
        assert cfg.get("a.b.missing", "dft") == "dft"
        assert cfg.get("a.x.y", None) is None

    def test_get_section(self, reset_singleton):
        cfg = ConfigFactory()
        cfg.set("db.host", "h")
        cfg.set("db.port", 1)
        parts = cfg.get_section("db")
        assert parts == {"host": "h", "port": 1}
        assert cfg.get_section("nonexistent") == {}

    def test_set_creates_nested(self, reset_singleton):
        cfg = ConfigFactory()
        cfg.set("outer.inner.val", 42)
        assert cfg._config["outer"]["inner"]["val"] == 42

    def test_to_dict_returns_copy(self, reset_singleton):
        cfg = ConfigFactory()
        cfg.set("k", 1)
        d = cfg.to_dict()
        assert d == {"k": 1}
        d["k"] = 2
        assert cfg.get("k") == 1  # 原配置不受影响

    def test_reload(self, tmp_path, reset_singleton, monkeypatch):
        # reload 内部始终应用环境变量覆盖，需隔离环境确保确定性
        for var in (
            "LLM_PROVIDER",
            "LLM_MODEL",
            "LLM_API_KEY",
            "HOST",
            "PORT",
            "DATABASE_URL",
            "AUTH_SECRET_KEY",
            "AUTH_EXPIRE_MINUTES",
            "CORS_ORIGINS",
            "TONGYI_API_KEY",
        ):
            monkeypatch.delenv(var, raising=False)
        p = _write_yaml(tmp_path, "llm:\n  provider: v1\n")
        cfg = ConfigFactory.load(str(p), env_file="nonexist.env", override_env=False)
        assert cfg.get("llm.provider") == "v1"
        # 修改文件后重载
        _write_yaml(tmp_path, "llm:\n  provider: v2\n")
        cfg.reload()
        assert cfg.get("llm.provider") == "v2"


class TestHelpers:
    def test_get_config_helper(self, reset_singleton):
        ConfigFactory().set("foo.bar", "hello")
        assert get_config("foo.bar") == "hello"
        assert get_config("foo.nope", 5) == 5

    def test_get_config_section_helper(self, reset_singleton):
        ConfigFactory().set("foo.bar", "hello")
        assert get_config_section("foo") == {"bar": "hello"}

    def test_override_env_sets_nested(self, reset_singleton, monkeypatch):
        # 直接调用 _override_from_env
        monkeypatch.setenv("AUTH_SECRET_KEY", "sk")
        monkeypatch.setenv("AUTH_EXPIRE_MINUTES", "30")
        cfg = ConfigFactory()
        cfg._override_from_env()
        assert cfg.get("auth.secret_key") == "sk"
        assert cfg.get("auth.expire_minutes") == 30
