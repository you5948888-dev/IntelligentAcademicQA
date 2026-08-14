"""简单LLM工厂

直接从环境变量读取配置，方便手动切换模型。
"""

import os
from typing import Optional
from dotenv import load_dotenv
from ..core import get_logger

logger = get_logger(__name__)

# 加载环境变量
load_dotenv()

# 模型配置表
MODEL_CONFIGS = {
    # 公司内网
    "qwen3-32b": {
        "name": "Qwen3-32B-FP8",
        "provider": "openai_compatible",
        "api_base": "http://1.194.201.134:50178",
        "model": "Qwen3-32B-FP8",
        "env_key": "LLM_QWEN3_32B_API_KEY",
    },
    
    # DeepSeek
    "deepseek-chat": {
        "name": "DeepSeek-V3",
        "provider": "openai_compatible",
        "api_base": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "env_key": "DEEPSEEK_API_KEY",
    },
    "deepseek-reasoner": {
        "name": "DeepSeek-R1",
        "provider": "openai_compatible",
        "api_base": "https://api.deepseek.com/v1",
        "model": "deepseek-reasoner",
        "env_key": "DEEPSEEK_API_KEY",
    },
    
    # MiMo
    "mimo-7b": {
        "name": "MiMo-7B",
        "provider": "openai_compatible",
        "api_base": "https://api.xiaomi.com/v1",
        "model": "MiMo-7B-RL",
        "env_key": "MIMO_API_KEY",
    },
    
    # 通义千问
    "tongyi-max": {
        "name": "通义千问Max",
        "provider": "tongyi",
        "model": "qwen-max",
        "env_key": "TONGYI_API_KEY",
    },
    "tongyi-plus": {
        "name": "通义千问Plus",
        "provider": "tongyi",
        "model": "qwen-plus",
        "env_key": "TONGYI_API_KEY",
    },
    "tongyi-turbo": {
        "name": "通义千问Turbo",
        "provider": "tongyi",
        "model": "qwen-turbo",
        "env_key": "TONGYI_API_KEY",
    },
    
    # OpenAI
    "gpt-4o": {
        "name": "GPT-4o",
        "provider": "openai_compatible",
        "api_base": "https://api.openai.com/v1",
        "model": "gpt-4o",
        "env_key": "OPENAI_API_KEY",
    },
    
    # 本地Ollama
    "ollama-qwen2": {
        "name": "Ollama-Qwen2",
        "provider": "openai_compatible",
        "api_base": "http://localhost:11434/v1",
        "model": "qwen2:7b",
        "env_key": None,
    },
}


def get_llm_config() -> dict:
    """获取当前LLM配置"""
    # 从环境变量读取模型选择
    model_id = os.getenv("LLM_MODEL", "deepseek-chat")
    
    # 获取模型配置
    config = MODEL_CONFIGS.get(model_id)
    if not config:
        logger.warning(f"未知模型: {model_id}，使用默认deepseek-chat")
        config = MODEL_CONFIGS["deepseek-chat"]
        model_id = "deepseek-chat"
    
    # 获取API Key
    api_key = ""
    if config.get("env_key"):
        api_key = os.getenv(config["env_key"], "")
    
    return {
        "model_id": model_id,
        "name": config["name"],
        "provider": config["provider"],
        "api_base": config.get("api_base"),
        "model": config["model"],
        "api_key": api_key,
    }


def create_llm(model_id: Optional[str] = None):
    """创建LLM实例
    
    Args:
        model_id: 模型ID（可选，默认从环境变量读取）
    
    Returns:
        LLM实例
    """
    if model_id:
        config = MODEL_CONFIGS.get(model_id)
        if not config:
            raise ValueError(f"未知模型: {model_id}")
        api_key = os.getenv(config.get("env_key", ""), "") if config.get("env_key") else ""
    else:
        # 从环境变量读取
        model_id = os.getenv("LLM_MODEL", "deepseek-chat")
        config = MODEL_CONFIGS.get(model_id, MODEL_CONFIGS["deepseek-chat"])
        api_key = os.getenv(config.get("env_key", ""), "") if config.get("env_key") else ""
    
    provider = config["provider"]
    
    logger.info(f"创建LLM: {config['name']} ({provider})")
    
    if provider == "openai_compatible":
        from openai import OpenAI
        return OpenAI(
            base_url=config.get("api_base"),
            api_key=api_key or "dummy",
        )
    elif provider == "tongyi":
        from langchain_community.llms.tongyi import Tongyi
        return Tongyi(model=config["model"], api_key=api_key)
    else:
        raise ValueError(f"不支持的provider: {provider}")


def get_current_model_info() -> dict:
    """获取当前模型信息"""
    config = get_llm_config()
    return {
        "model_id": config["model_id"],
        "name": config["name"],
        "provider": config["provider"],
        "api_base": config.get("api_base"),
        "has_api_key": bool(config.get("api_key")),
    }


def list_available_models() -> list:
    """列出所有可用模型"""
    result = []
    for model_id, config in MODEL_CONFIGS.items():
        env_key = config.get("env_key")
        has_key = bool(os.getenv(env_key, "")) if env_key else True
        
        result.append({
            "model_id": model_id,
            "name": config["name"],
            "provider": config["provider"],
            "has_api_key": has_key,
        })
    
    return result
