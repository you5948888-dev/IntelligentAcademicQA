"""配置验证模块。

提供配置验证功能：
- 启动前检查
- 依赖验证
- 环境验证
"""

import os
import sys
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from pathlib import Path

from ..core import get_logger

logger = get_logger(__name__)


@dataclass
class ValidationResult:
    """验证结果。"""
    valid: bool
    errors: List[str]
    warnings: List[str]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "valid": self.valid,
            "errors": self.errors,
            "warnings": self.warnings,
        }


class ConfigValidator:
    """配置验证器。
    
    使用示例：
        validator = ConfigValidator()
        result = validator.validate_all()
        if not result.valid:
            print(result.errors)
    """
    
    def __init__(self):
        """初始化验证器。"""
        self.logger = get_logger("validator")
    
    def validate_all(self) -> ValidationResult:
        """执行所有验证。"""
        errors = []
        warnings = []
        
        # 1. 检查Python版本
        py_result = self._check_python_version()
        errors.extend(py_result.errors)
        warnings.extend(py_result.warnings)
        
        # 2. 检查依赖
        dep_result = self._check_dependencies()
        errors.extend(dep_result.errors)
        warnings.extend(dep_result.warnings)
        
        # 3. 检查环境变量
        env_result = self._check_environment()
        errors.extend(env_result.errors)
        warnings.extend(env_result.warnings)
        
        # 4. 检查目录
        dir_result = self._check_directories()
        errors.extend(dir_result.errors)
        warnings.extend(dir_result.warnings)
        
        # 5. 检查配置文件
        config_result = self._check_config()
        errors.extend(config_result.errors)
        warnings.extend(config_result.warnings)
        
        return ValidationResult(
            valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
        )
    
    def _check_python_version(self) -> ValidationResult:
        """检查Python版本。"""
        errors = []
        warnings = []
        
        version = sys.version_info
        if version.major < 3 or (version.major == 3 and version.minor < 10):
            errors.append(f"Python版本过低: {version.major}.{version.minor}, 需要3.10+")
        
        return ValidationResult(valid=len(errors) == 0, errors=errors, warnings=warnings)
    
    def _check_dependencies(self) -> ValidationResult:
        """检查依赖。"""
        errors = []
        warnings = []
        
        required = [
            "fastapi",
            "uvicorn",
            "langchain",
            "chromadb",
            "sqlalchemy",
        ]
        
        optional = [
            "redis",
            "prometheus_client",
            "psutil",
        ]
        
        for package in required:
            try:
                __import__(package)
            except ImportError:
                errors.append(f"缺少必需依赖: {package}")
        
        for package in optional:
            try:
                __import__(package)
            except ImportError:
                warnings.append(f"缺少可选依赖: {package}")
        
        return ValidationResult(valid=len(errors) == 0, errors=errors, warnings=warnings)
    
    def _check_environment(self) -> ValidationResult:
        """检查环境变量。"""
        errors = []
        warnings = []
        
        # 检查API Key
        api_key = os.getenv("TONGYI_API_KEY")
        if not api_key:
            warnings.append("未配置TONGYI_API_KEY，LLM功能可能不可用")
        
        return ValidationResult(valid=len(errors) == 0, errors=errors, warnings=warnings)
    
    def _check_directories(self) -> ValidationResult:
        """检查目录。"""
        errors = []
        warnings = []
        
        required_dirs = ["data", "logs"]
        
        for dir_name in required_dirs:
            dir_path = Path(dir_name)
            if not dir_path.exists():
                try:
                    dir_path.mkdir(parents=True, exist_ok=True)
                    warnings.append(f"创建目录: {dir_name}")
                except Exception as e:
                    errors.append(f"无法创建目录 {dir_name}: {e}")
        
        return ValidationResult(valid=len(errors) == 0, errors=errors, warnings=warnings)
    
    def _check_config(self) -> ValidationResult:
        """检查配置文件。"""
        errors = []
        warnings = []
        
        config_path = Path("config/config.yaml")
        if not config_path.exists():
            warnings.append("配置文件不存在，将使用默认配置")
        
        return ValidationResult(valid=len(errors) == 0, errors=errors, warnings=warnings)


class StartupChecker:
    """启动检查器。
    
    在应用启动前执行各种检查。
    """
    
    def __init__(self):
        """初始化启动检查器。"""
        self.logger = get_logger("startup")
    
    def check(self) -> bool:
        """执行启动检查。
        
        Returns:
            是否通过检查
        """
        self.logger.info("执行启动检查...")
        
        validator = ConfigValidator()
        result = validator.validate_all()
        
        # 输出警告
        for warning in result.warnings:
            self.logger.warning(f"[警告] {warning}")
        
        # 输出错误
        for error in result.errors:
            self.logger.error(f"[错误] {error}")
        
        if result.valid:
            self.logger.info("启动检查通过 ✓")
        else:
            self.logger.error("启动检查失败 ✗")
        
        return result.valid


# 便捷函数
def validate_config() -> Dict[str, Any]:
    """验证配置。"""
    validator = ConfigValidator()
    return validator.validate_all().to_dict()


def check_startup() -> bool:
    """检查启动条件。"""
    checker = StartupChecker()
    return checker.check()
