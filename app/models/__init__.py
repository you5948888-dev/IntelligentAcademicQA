"""模型模块。

提供数据模型和配置管理：
- 用户模型
- 对话模型
- 文档模型
- 模型配置
- 网络检测
"""

from .user import User
from .conversation import Conversation, Message
from .document import Document, Feedback
from .user_profile import UserProfile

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
    # 数据模型
    "User",
    "Conversation",
    "Message",
    "Document",
    "Feedback",
    "UserProfile",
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
