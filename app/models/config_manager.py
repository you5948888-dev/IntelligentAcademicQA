"""模型配置管理模块。

支持：
- YAML配置文件
- 环境变量覆盖
- 自动检测内网/公网
- 动态模型切换
"""

import os
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml
from dotenv import load_dotenv

from ..core import get_logger

logger = get_logger(__name__)


class ModelStatus(StrEnum):
    """模型状态"""

    ACTIVE = "active"
    INACTIVE = "inactive"


@dataclass
class ModelConfig:
    """模型配置"""

    name: str
    provider: str
    model: str
    api_base: str | None = None
    api_key: str | None = None
    max_tokens: int = 4096
    temperature: float = 0.7
    dimension: int | None = None
    status: ModelStatus = ModelStatus.ACTIVE
    network: str = "public"
    description: str = ""


class ModelConfigManager:
    """模型配置管理器"""

    _instance: Optional["ModelConfigManager"] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if hasattr(self, "_initialized"):
            return

        self._initialized = True
        self.logger = get_logger("model_config")

        # 加载环境变量
        load_dotenv()

        # 模型配置
        self.configs: Dict[str, Dict[str, ModelConfig]] = {
            "llm": {},
            "embedding": {},
            "multimodal": {},
            "reranker": {},
        }

        # 默认模型
        self.defaults: Dict[str, str] = {}

        # 自动选择优先级
        self.auto_priority: Dict[str, Dict[str, str]] = {}

        # 任务映射
        self.task_mapping: Dict[str, Dict] = {}

        # 加载配置
        self._load_config()

    def _load_config(self, config_path: str = "config/models.yaml") -> None:
        """加载模型配置（整体替换，避免与既有配置叠加）。"""
        path = Path(config_path)
        if not path.exists():
            self.logger.warning(f"模型配置文件不存在: {config_path}")
            self._load_default_config()
            return

        with open(path, encoding="utf-8") as f:
            config = yaml.safe_load(f)

        # 清空既有配置，确保重载为整体替换而非增量叠加
        self.configs = {key: {} for key in self.configs}
        self.defaults = {}
        self.auto_priority = {}
        self.task_mapping = {}

        # 解析每种模型类型
        for model_type in ["llm", "embedding", "multimodal", "reranker"]:
            type_config = config.get(model_type, {})
            self.defaults[model_type] = type_config.get("default", "auto")

            # 加载自动选择优先级
            self.auto_priority[model_type] = type_config.get("auto_priority", {})

            for model_id, model_config in type_config.get("models", {}).items():
                # 从环境变量读取API Key
                api_key = model_config.get("api_key", "")
                if not api_key:
                    env_key = (
                        model_config.get("env_key")
                        or f"{model_type.upper()}_{model_id.upper().replace('-', '_')}_API_KEY"
                    )
                    api_key = os.getenv(env_key, "")

                # 从环境变量读取API Base
                api_base = model_config.get("api_base", "")
                if not api_base and model_config.get("api_base_env"):
                    api_base = os.getenv(model_config["api_base_env"], "")

                self.configs[model_type][model_id] = ModelConfig(
                    name=model_config.get("name", model_id),
                    provider=model_config.get("provider", "openai_compatible"),
                    model=model_config.get("model", ""),
                    api_base=api_base,
                    api_key=api_key,
                    max_tokens=model_config.get("max_tokens", 4096),
                    temperature=model_config.get("temperature", 0.7),
                    dimension=model_config.get("dimension"),
                    status=ModelStatus(model_config.get("status", "active")),
                    network=model_config.get("network", "public"),
                    description=model_config.get("description", ""),
                )

        # 加载任务映射
        self.task_mapping = config.get("task_mapping", {})

        self.logger.info(f"模型配置加载完成: {config_path}")

    def _load_default_config(self) -> None:
        """加载默认配置（从环境变量）"""
        self.configs["llm"]["default"] = ModelConfig(
            name="通义千问",
            provider="tongyi",
            model="qwen-turbo",
            api_key=os.getenv("TONGYI_API_KEY", ""),
            max_tokens=2048,
            temperature=0.3,
        )
        self.defaults["llm"] = "default"
        self.logger.info("使用默认模型配置（从环境变量）")

    def get_config(
        self,
        model_type: str,
        model_id: str | None = None,
    ) -> ModelConfig | None:
        """获取模型配置"""
        # 如果是auto模式，自动选择
        if model_id is None or model_id == "auto":
            model_id = self._auto_select_model(model_type)

        return self.configs.get(model_type, {}).get(model_id)

    def _auto_select_model(self, model_type: str) -> str:
        """自动选择模型"""
        from .network_detector import is_internal_available

        priority = self.auto_priority.get(model_type, {})

        if is_internal_available():
            model_id = priority.get("internal", "")
            self.logger.info(f"自动选择内网模型: {model_id}")
        else:
            model_id = priority.get("public", "")
            self.logger.info(f"自动选择公网模型: {model_id}")

        return model_id

    def get_default(self, model_type: str) -> ModelConfig | None:
        """获取默认模型配置"""
        default_id = self.defaults.get(model_type, "auto")
        return self.get_config(model_type, default_id)

    def get_task_config(self, task: str) -> Dict[str, Any]:
        """获取任务配置"""
        return self.task_mapping.get(task, {})

    def get_model_for_task(self, task: str) -> Tuple[ModelConfig | None, Dict[str, Any]]:
        """获取任务对应的模型配置"""
        task_config = self.task_mapping.get(task, {})

        # 获取模型ID
        model_id = task_config.get("model")
        if not model_id:
            model_id = self.defaults.get("llm", "auto")

        # 获取模型配置
        model_config = self.get_config("llm", model_id)

        # 获取任务参数
        params = {
            "max_tokens": task_config.get("max_tokens", 2048),
            "temperature": task_config.get("temperature", 0.7),
        }

        return model_config, params

    def list_models(
        self,
        model_type: str | None = None,
        active_only: bool = True,
    ) -> List[Dict[str, Any]]:
        """列出所有模型"""
        result = []

        types = [model_type] if model_type else ["llm", "embedding", "multimodal", "reranker"]

        for mtype in types:
            for model_id, config in self.configs.get(mtype, {}).items():
                if active_only and config.status != ModelStatus.ACTIVE:
                    continue

                result.append(
                    {
                        "type": mtype,
                        "id": model_id,
                        "name": config.name,
                        "provider": config.provider,
                        "network": config.network,
                        "status": config.status.value,
                        "is_default": model_id == self.defaults.get(mtype),
                    }
                )

        return result

    def set_default(self, model_type: str, model_id: str) -> bool:
        """设置默认模型"""
        if model_id in self.configs.get(model_type, {}) or model_id == "auto":
            self.defaults[model_type] = model_id
            self.logger.info(f"设置默认{model_type}模型: {model_id}")
            return True
        return False


# 全局实例
model_config_manager = ModelConfigManager()


# 便捷函数
def get_model_config(model_type: str, model_id: str | None = None) -> ModelConfig | None:
    """获取模型配置"""
    return model_config_manager.get_config(model_type, model_id)


def get_default_model(model_type: str) -> ModelConfig | None:
    """获取默认模型"""
    return model_config_manager.get_default(model_type)


def get_model_for_task(task: str) -> Tuple[ModelConfig | None, Dict[str, Any]]:
    """获取任务模型"""
    return model_config_manager.get_model_for_task(task)
