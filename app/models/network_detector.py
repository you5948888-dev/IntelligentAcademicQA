"""网络检测和模型自动选择模块。

功能：
- 自动检测内网可用性
- 根据网络环境选择模型
- 支持手动配置覆盖
"""

import socket
import httpx
from typing import Optional, Tuple
from ..core import get_logger, get_config

logger = get_logger(__name__)


class NetworkDetector:
    """网络检测器"""
    
    # 内网模型地址
    INTERNAL_API_BASE = "http://1.194.201.134:50178"
    
    @classmethod
    def is_internal_available(cls, timeout: float = 3.0) -> bool:
        """检测内网是否可用
        
        Args:
            timeout: 超时时间（秒）
        
        Returns:
            内网是否可用
        """
        try:
            # 尝试连接内网API
            response = httpx.get(
                f"{cls.INTERNAL_API_BASE}/v1/models",
                timeout=timeout,
            )
            return response.status_code == 200
        except Exception as e:
            logger.debug(f"内网不可用: {e}")
            return False
    
    @classmethod
    def get_network_type(cls) -> str:
        """获取当前网络类型
        
        Returns:
            "internal" 或 "public"
        """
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
            "llm": "deepseek-chat",  # 默认公网模型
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
        """选择模型
        
        Args:
            model_type: 模型类型 (llm/embedding/reranker)
            force_network: 强制指定网络类型 (internal/public)
            force_model: 强制指定模型ID
        
        Returns:
            (网络类型, 模型ID)
        """
        # 1. 如果强制指定模型，直接返回
        if force_model:
            network = force_network or "public"
            logger.info(f"使用指定模型: {force_model}")
            return network, force_model
        
        # 2. 如果强制指定网络类型
        if force_network:
            model_id = cls.NETWORK_MODEL_MAP.get(force_network, {}).get(model_type)
            logger.info(f"使用{force_network}网络模型: {model_id}")
            return force_network, model_id
        
        # 3. 自动检测网络
        network_type = NetworkDetector.get_network_type()
        model_id = cls.NETWORK_MODEL_MAP.get(network_type, {}).get(model_type)
        
        logger.info(f"自动选择: 网络={network_type}, 模型={model_id}")
        return network_type, model_id
    
    @classmethod
    def get_preferred_model(cls, model_type: str = "llm") -> str:
        """获取首选模型
        
        优先级：
        1. 配置文件中的 default（如果不是 "auto"）
        2. 环境变量
        3. 自动检测
        """
        # 从配置获取
        from ..models.config_manager import model_config_manager
        
        default = model_config_manager.defaults.get(model_type, "")
        
        # 如果不是 auto，直接使用配置的模型
        if default and default != "auto":
            return default
        
        # 自动选择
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
