"""模型模块。

提供模型配置和管理功能：
- 模型配置管理
- 任务路由
- LLM工厂
"""

from .config_manager import (
    ModelConfigManager,
    ModelConfig,
    ModelStatus,
    model_config_manager,
    get_model_config,
    get_default_model,
    get_model_for_task,
)

__all__ = [
    "ModelConfigManager",
    "ModelConfig",
    "ModelStatus",
    "model_config_manager",
    "get_model_config",
    "get_default_model",
    "get_model_for_task",
]
