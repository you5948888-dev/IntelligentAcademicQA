"""配置验证器的纯规则单测（环境/目录/配置检查），避免污染真实工作目录。"""

from app.core.validator import (
    ConfigValidator,
    StartupChecker,
    ValidationResult,
    validate_config,
)


def _in_tmp(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)


class TestValidationResult:
    def test_to_dict(self):
        result = ValidationResult(valid=True, errors=[], warnings=["w"])
        assert result.to_dict() == {"valid": True, "errors": [], "warnings": ["w"]}


class TestConfigValidator:
    def test_python_version_valid(self):
        assert ConfigValidator()._check_python_version().valid is True

    def test_environment_warns_without_api_key(self, monkeypatch):
        monkeypatch.delenv("TONGYI_API_KEY", raising=False)
        result = ConfigValidator()._check_environment()
        assert any("TONGYI_API_KEY" in w for w in result.warnings)

    def test_environment_ok_with_api_key(self, monkeypatch):
        monkeypatch.setenv("TONGYI_API_KEY", "sk-test")
        result = ConfigValidator()._check_environment()
        assert result.warnings == []

    def test_config_missing_warns(self, monkeypatch, tmp_path):
        _in_tmp(monkeypatch, tmp_path)
        result = ConfigValidator()._check_config()
        assert any("配置文件" in w for w in result.warnings)

    def test_validate_all_is_valid_with_warnings(self, monkeypatch, tmp_path):
        _in_tmp(monkeypatch, tmp_path)
        monkeypatch.delenv("TONGYI_API_KEY", raising=False)
        result = ConfigValidator().validate_all()
        # 不应有致命错误（Python 版本/必需依赖均满足）。
        assert result.valid is True

    def test_validate_config_dict(self, monkeypatch, tmp_path):
        _in_tmp(monkeypatch, tmp_path)
        assert set(validate_config()) == {"valid", "errors", "warnings"}


def test_startup_checker_returns_bool(monkeypatch, tmp_path):
    _in_tmp(monkeypatch, tmp_path)
    monkeypatch.delenv("TONGYI_API_KEY", raising=False)
    assert isinstance(StartupChecker().check(), bool)
