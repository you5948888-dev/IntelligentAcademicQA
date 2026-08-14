"""模型模块。

提供模型配置和管理功能：
- 模型配置管理
- 网络检测
- 任务路由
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

from .network_detector import (
    NetworkDetector,
    ModelSelector,
    get_network_type,
    is_internal_available,
    select_model,
)

__all__ = [
    # 配置管理
    "ModelConfigManager",
    "ModelConfig",
    "ModelStatus",
    "model_config_manager",
    "get_model_config",
    "get_default_model",
    "get_model_for_task",
    # 网络检测
    "NetworkDetector",
    "ModelSelector",
    "get_network_type",
    "is_internal_available",
    "select_model",
]
