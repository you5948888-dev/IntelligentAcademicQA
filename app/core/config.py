"""配置工厂模块。

提供统一的配置管理功能：
- 配置文件加载（YAML、JSON、.env）
- 环境变量覆盖
- 配置验证
- 配置热更新（可选）
"""

import os
from pathlib import Path
from typing import Any, Optional

import yaml
from dotenv import load_dotenv


class ConfigFactory:
    """配置工厂类。

    使用示例：
        # 初始化配置
        config = ConfigFactory.load("config/config.yaml")

        # 获取配置值
        db_host = config.get("database.host", "localhost")

        # 获取嵌套配置
        llm_config = config.get_section("llm")
    """

    _instance: Optional["ConfigFactory"] = None
    _config: dict[str, Any] = {}
    _config_path: Path | None = None

    def __new__(cls):
        """单例模式。"""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @classmethod
    def load(
        cls,
        config_path: str = "config/config.yaml",
        env_file: str = ".env",
        override_env: bool = True,
    ) -> "ConfigFactory":
        """加载配置文件。

        Args:
            config_path: 配置文件路径
            env_file: 环境变量文件路径
            override_env: 是否用环境变量覆盖配置

        Returns:
            ConfigFactory实例
        """
        instance = cls()
        instance._config_path = Path(config_path)

        # 加载环境变量
        if Path(env_file).exists():
            load_dotenv(env_file)

        # 加载YAML配置
        if instance._config_path.exists():
            with open(instance._config_path, encoding="utf-8") as f:
                instance._config = yaml.safe_load(f) or {}

        # 用环境变量覆盖配置
        if override_env:
            instance._override_from_env()

        return instance

    def _override_from_env(self) -> None:
        """用环境变量覆盖配置。"""
        # LLM配置
        if os.getenv("LLM_PROVIDER"):
            self._config.setdefault("llm", {})["provider"] = os.getenv("LLM_PROVIDER")
        if os.getenv("LLM_MODEL"):
            self._config.setdefault("llm", {})["model"] = os.getenv("LLM_MODEL")
        if os.getenv("LLM_API_KEY"):
            self._config.setdefault("llm", {})["api_key"] = os.getenv("LLM_API_KEY")

        # 服务器配置
        if os.getenv("HOST"):
            self._config.setdefault("server", {})["host"] = os.getenv("HOST")
        if os.getenv("PORT"):
            self._config.setdefault("server", {})["port"] = int(os.getenv("PORT", "8089"))

        # 数据库配置
        if os.getenv("DATABASE_URL"):
            self._config.setdefault("database", {})["url"] = os.getenv("DATABASE_URL")

        # 认证配置
        if os.getenv("AUTH_SECRET_KEY"):
            self._config.setdefault("auth", {})["secret_key"] = os.getenv("AUTH_SECRET_KEY")
        if os.getenv("AUTH_EXPIRE_MINUTES"):
            self._config.setdefault("auth", {})["expire_minutes"] = int(
                os.getenv("AUTH_EXPIRE_MINUTES")
            )

        # CORS 配置（逗号分隔的源列表）
        if os.getenv("CORS_ORIGINS"):
            origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
            self._config.setdefault("server", {})["cors_origins"] = origins

        # 通义千问API Key
        if os.getenv("TONGYI_API_KEY"):
            self._config.setdefault("llm", {})["api_key"] = os.getenv("TONGYI_API_KEY")

    def get(self, key: str, default: Any = None) -> Any:
        """获取配置值。

        支持点号分隔的嵌套键，例如：llm.model

        Args:
            key: 配置键
            default: 默认值

        Returns:
            配置值
        """
        keys = key.split(".")
        value = self._config

        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
            else:
                return default

        return value if value is not None else default

    def get_section(self, section: str) -> dict[str, Any]:
        """获取配置段。

        Args:
            section: 配置段名称

        Returns:
            配置段字典
        """
        return self._config.get(section, {})

    def set(self, key: str, value: Any) -> None:
        """设置配置值。

        Args:
            key: 配置键（支持点号分隔）
            value: 配置值
        """
        keys = key.split(".")
        config = self._config

        for k in keys[:-1]:
            config = config.setdefault(k, {})

        config[keys[-1]] = value

    def to_dict(self) -> dict[str, Any]:
        """导出为字典。"""
        return self._config.copy()

    def reload(self) -> None:
        """重新加载配置文件。"""
        if self._config_path and self._config_path.exists():
            with open(self._config_path, encoding="utf-8") as f:
                self._config = yaml.safe_load(f) or {}
            self._override_from_env()


# 便捷函数
def get_config(key: str, default: Any = None) -> Any:
    """获取配置值的便捷函数。"""
    return ConfigFactory().get(key, default)


def get_config_section(section: str) -> dict[str, Any]:
    """获取配置段的便捷函数。"""
    return ConfigFactory().get_section(section)
