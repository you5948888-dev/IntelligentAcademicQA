"""安全模块。

提供安全功能：
- 输入验证
- XSS防护
- SQL注入防护
- 内容过滤
"""

import re
import html
from typing import Any, Dict, List, Optional

from ..core import get_logger

logger = get_logger(__name__)


class InputSanitizer:
    """输入清理器。
    
    使用示例：
        sanitizer = InputSanitizer()
        clean_input = sanitizer.sanitize(user_input)
    """
    
    # 危险字符模式
    DANGEROUS_PATTERNS = [
        r'<script.*?>.*?</script>',  # Script标签
        r'javascript:',  # JavaScript协议
        r'on\w+\s*=',  # 事件处理器
        r'<iframe.*?>.*?</iframe>',  # iframe
        r'<object.*?>.*?</object>',  # object
        r'<embed.*?>.*?</embed>',  # embed
    ]
    
    def __init__(self):
        """初始化输入清理器。"""
        self.logger = get_logger("sanitizer")
    
    def sanitize(self, text: str) -> str:
        """清理输入。
        
        Args:
            text: 原始输入
            
        Returns:
            清理后的输入
        """
        if not text:
            return ""
        
        # HTML转义
        text = html.escape(text)
        
        # 移除危险模式
        for pattern in self.DANGEROUS_PATTERNS:
            text = re.sub(pattern, '', text, flags=re.IGNORECASE)
        
        # 移除控制字符
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
        
        return text.strip()
    
    def validate_length(self, text: str, max_length: int = 10000) -> bool:
        """验证长度。"""
        return len(text) <= max_length
    
    def validate_query(self, query: str) -> Dict[str, Any]:
        """验证查询。
        
        Args:
            query: 用户查询
            
        Returns:
            {"valid": bool, "message": str}
        """
        if not query or not query.strip():
            return {"valid": False, "message": "查询不能为空"}
        
        if len(query) > 1000:
            return {"valid": False, "message": "查询过长（最大1000字符）"}
        
        if len(query) < 2:
            return {"valid": False, "message": "查询过短（最少2字符）"}
        
        return {"valid": True, "message": "OK"}


class SQLInjectionProtector:
    """SQL注入防护。"""
    
    # SQL注入模式
    SQL_PATTERNS = [
        r"(\b(SELECT|INSERT|UPDATE|DELETE|DROP|CREATE|ALTER|EXEC|EXECUTE)\b)",
        r"(--|#|/\*|\*/)",
        r"(\b(OR|AND)\b\s+\d+\s*=\s*\d+)",
        r"(\'\s*(OR|AND)\s*\')",
        r"(\bUNION\b\s+\bSELECT\b)",
    ]
    
    def __init__(self):
        """初始化SQL注入防护。"""
        self.logger = get_logger("sql_protector")
    
    def detect(self, text: str) -> bool:
        """检测SQL注入。
        
        Args:
            text: 输入文本
            
        Returns:
            是否检测到SQL注入
        """
        text_upper = text.upper()
        
        for pattern in self.SQL_PATTERNS:
            if re.search(pattern, text_upper, re.IGNORECASE):
                self.logger.warning(f"检测到SQL注入尝试: {text[:50]}...")
                return True
        
        return False
    
    def protect(self, text: str) -> str:
        """防护SQL注入。"""
        # 转义特殊字符
        text = text.replace("'", "''")
        text = text.replace(";", "")
        text = text.replace("--", "")
        text = text.replace("/*", "")
        text = text.replace("*/", "")
        
        return text


class ContentFilter:
    """内容过滤器。"""
    
    # 敏感词列表（示例）
    SENSITIVE_WORDS = [
        # 可以根据需要添加
    ]
    
    def __init__(self):
        """初始化内容过滤器。"""
        self.logger = get_logger("content_filter")
    
    def filter(self, text: str) -> str:
        """过滤内容。"""
        filtered = text
        
        for word in self.SENSITIVE_WORDS:
            if word in filtered:
                filtered = filtered.replace(word, "*" * len(word))
                self.logger.info(f"过滤敏感词: {word}")
        
        return filtered
    
    def contains_sensitive(self, text: str) -> bool:
        """检查是否包含敏感词。"""
        for word in self.SENSITIVE_WORDS:
            if word in text:
                return True
        return False


class SecurityMiddleware:
    """安全中间件。"""
    
    def __init__(self):
        """初始化安全中间件。"""
        self.sanitizer = InputSanitizer()
        self.sql_protector = SQLInjectionProtector()
        self.content_filter = ContentFilter()
        self.logger = get_logger("security")
    
    def check_input(self, text: str) -> Dict[str, Any]:
        """检查输入安全性。
        
        Args:
            text: 用户输入
            
        Returns:
            {"safe": bool, "message": str, "sanitized": str}
        """
        # 检测SQL注入
        if self.sql_protector.detect(text):
            return {
                "safe": False,
                "message": "检测到潜在的SQL注入",
                "sanitized": None,
            }
        
        # 清理输入
        sanitized = self.sanitizer.sanitize(text)
        
        # 验证长度
        if not self.sanitizer.validate_length(sanitized):
            return {
                "safe": False,
                "message": "输入过长",
                "sanitized": None,
            }
        
        return {
            "safe": True,
            "message": "OK",
            "sanitized": sanitized,
        }


# 便捷函数
def sanitize_input(text: str) -> str:
    """清理输入。"""
    sanitizer = InputSanitizer()
    return sanitizer.sanitize(text)


def check_sql_injection(text: str) -> bool:
    """检查SQL注入。"""
    protector = SQLInjectionProtector()
    return protector.detect(text)
