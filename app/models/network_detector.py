"""网络检测和模型自动选择模块。

功能：
- 自动检测内网可用性
- 根据网络环境选择模型
- 支持手动配置覆盖
"""

import os
import httpx
from typing import Optional, Tuple
from ..core import get_logger, get_config

logger = get_logger(__name__)


class NetworkDetector:
    """网络检测器"""
    
    @classmethod
    def get_internal_api_base(cls) -> str:
        """获取内网API地址（从环境变量读取）"""
        return os.getenv("INTERNAL_API_BASE", "")
    
    @classmethod
    def is_internal_available(cls, timeout: float = 3.0) -> bool:
        """检测内网是否可用"""
        internal_api = cls.get_internal_api_base()
        if not internal_api:
            return False
        
        try:
            response = httpx.get(
                f"{internal_api}/v1/models",
                timeout=timeout,
            )
            return response.status_code == 200
        except Exception as e:
            logger.debug(f"内网不可用: {e}")
            return False
    
    @classmethod
    def get_network_type(cls) -> str:
        """获取当前网络类型"""
        if cls.is_internal_available():
            return "internal"
        return "public"


class ModelSelector:
    """模型选择器"""
    
    # 网络-模型映射
    NETWORK_MODEL_MAP = {
        "internal": {
            "llm": "qwen3-32b",
            "embedding": "bgem3",
            "reranker": "bge-reranker",
        },
        "public": {
            "llm": "deepseek-chat",
            "embedding": "bge-local",
            "reranker": "bge-reranker",
        },
    }
    
    @classmethod
    def select_model(
        cls,
        model_type: str = "llm",
        force_network: Optional[str] = None,
        force_model: Optional[str] = None,
    ) -> Tuple[str, str]:
        """选择模型"""
        if force_model:
            network = force_network or "public"
            logger.info(f"使用指定模型: {force_model}")
            return network, force_model
        
        if force_network:
            model_id = cls.NETWORK_MODEL_MAP.get(force_network, {}).get(model_type)
            logger.info(f"使用{force_network}网络模型: {model_id}")
            return force_network, model_id
        
        network_type = NetworkDetector.get_network_type()
        model_id = cls.NETWORK_MODEL_MAP.get(network_type, {}).get(model_type)
        
        logger.info(f"自动选择: 网络={network_type}, 模型={model_id}")
        return network_type, model_id
    
    @classmethod
    def get_preferred_model(cls, model_type: str = "llm") -> str:
        """获取首选模型"""
        from ..models.config_manager import model_config_manager
        
        default = model_config_manager.defaults.get(model_type, "")
        
        if default and default != "auto":
            return default
        
        _, model_id = cls.select_model(model_type)
        return model_id


# 便捷函数
def get_network_type() -> str:
    """获取网络类型"""
    return NetworkDetector.get_network_type()


def is_internal_available() -> bool:
    """检测内网是否可用"""
    return NetworkDetector.is_internal_available()


def select_model(model_type: str = "llm") -> str:
    """选择模型"""
    _, model_id = ModelSelector.select_model(model_type)
    return model_id
