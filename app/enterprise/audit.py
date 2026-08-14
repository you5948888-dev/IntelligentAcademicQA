"""企业级审计日志模块。

支持：
- 操作审计
- 安全审计
- 合规审计
"""

import json
import time
from typing import Dict, Any, Optional, List
from datetime import datetime
from dataclasses import dataclass, asdict
from enum import Enum

from ..core import get_logger

logger = get_logger(__name__)


class AuditAction(str, Enum):
    """审计动作。"""
    # 用户操作
    USER_LOGIN = "user.login"
    USER_LOGOUT = "user.logout"
    USER_REGISTER = "user.register"
    USER_UPDATE = "user.update"
    USER_DELETE = "user.delete"
    
    # 对话操作
    CONVERSATION_CREATE = "conversation.create"
    CONVERSATION_DELETE = "conversation.delete"
    CONVERSATION_UPDATE = "conversation.update"
    
    # 知识库操作
    KNOWLEDGE_UPLOAD = "knowledge.upload"
    KNOWLEDGE_DELETE = "knowledge.delete"
    KNOWLEDGE_REINDEX = "knowledge.reindex"
    
    # 查询操作
    QUERY_SUBMIT = "query.submit"
    QUERY_FEEDBACK = "query.feedback"
    
    # 系统操作
    SYSTEM_CONFIG_UPDATE = "system.config.update"
    SYSTEM_CACHE_CLEAR = "system.cache.clear"
    SYSTEM_REINDEX = "system.reindex"


class AuditLevel(str, Enum):
    """审计级别。"""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class AuditLog:
    """审计日志。"""
    id: str
    timestamp: float
    action: AuditAction
    level: AuditLevel
    user_id: Optional[str]
    resource_type: Optional[str]
    resource_id: Optional[str]
    details: Dict[str, Any]
    ip_address: Optional[str]
    user_agent: Optional[str]
    status: str = "success"
    error_message: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
    
    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, default=str)


class AuditLogger:
    """审计日志记录器。"""
    
    _instance: Optional["AuditLogger"] = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if hasattr(self, '_initialized'):
            return
        
        self._initialized = True
        self.logger = get_logger("audit")
        self.logs: List[AuditLog] = []
        self.max_logs = 100000  # 最大日志数
        
        # 统计
        self.stats = {
            "total": 0,
            "by_action": {},
            "by_level": {},
            "errors": 0,
        }
    
    def log(
        self,
        action: AuditAction,
        level: AuditLevel = AuditLevel.INFO,
        user_id: Optional[str] = None,
        resource_type: Optional[str] = None,
        resource_id: Optional[str] = None,
        details: Dict[str, Any] = None,
        ip_address: Optional[str] = None,
        user_agent: Optional[str] = None,
        status: str = "success",
        error_message: Optional[str] = None,
    ) -> str:
        """记录审计日志。"""
        import uuid
        
        audit_log = AuditLog(
            id=str(uuid.uuid4())[:8],
            timestamp=time.time(),
            action=action,
            level=level,
            user_id=user_id,
            resource_type=resource_type,
            resource_id=resource_id,
            details=details or {},
            ip_address=ip_address,
            user_agent=user_agent,
            status=status,
            error_message=error_message,
        )
        
        # 存储日志
        self.logs.append(audit_log)
        
        # 超出限制，删除旧日志
        if len(self.logs) > self.max_logs:
            self.logs = self.logs[-self.max_logs:]
        
        # 更新统计
        self.stats["total"] += 1
        self.stats["by_action"][action.value] = self.stats["by_action"].get(action.value, 0) + 1
        self.stats["by_level"][level.value] = self.stats["by_level"].get(level.value, 0) + 1
        
        if status == "error":
            self.stats["errors"] += 1
        
        # 输出日志
        log_msg = f"[{action.value}] user={user_id} status={status}"
        if level == AuditLevel.ERROR or level == AuditLevel.CRITICAL:
            self.logger.error(log_msg)
        elif level == AuditLevel.WARNING:
            self.logger.warning(log_msg)
        else:
            self.logger.info(log_msg)
        
        return audit_log.id
    
    def get_logs(
        self,
        action: Optional[AuditAction] = None,
        user_id: Optional[str] = None,
        level: Optional[AuditLevel] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """获取审计日志。"""
        filtered = self.logs
        
        if action:
            filtered = [l for l in filtered if l.action == action]
        if user_id:
            filtered = [l for l in filtered if l.user_id == user_id]
        if level:
            filtered = [l for l in filtered if l.level == level]
        
        # 按时间倒序
        filtered.sort(key=lambda x: x.timestamp, reverse=True)
        
        return [log.to_dict() for log in filtered[offset:offset + limit]]
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息。"""
        return self.stats
    
    def get_user_activity(self, user_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        """获取用户活动。"""
        return self.get_logs(user_id=user_id, limit=limit)


# 全局实例
audit_logger = AuditLogger()


# 便捷函数
def log_audit(
    action: AuditAction,
    user_id: Optional[str] = None,
    details: Dict[str, Any] = None,
    **kwargs,
) -> str:
    """记录审计日志。"""
    return audit_logger.log(
        action=action,
        user_id=user_id,
        details=details,
        **kwargs,
    )
