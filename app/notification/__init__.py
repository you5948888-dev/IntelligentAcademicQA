"""通知模块。

提供通知功能：
- 邮件通知
- 钉钉通知
- Webhook通知
"""

import json
from typing import Dict, Any, Optional, List
from abc import ABC, abstractmethod
from dataclasses import dataclass

from ..core import get_logger

logger = get_logger(__name__)


@dataclass
class Notification:
    """通知。"""
    title: str
    content: str
    level: str = "info"  # info, warning, error
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class BaseNotifier(ABC):
    """通知器基类。"""
    
    @abstractmethod
    def send(self, notification: Notification) -> bool:
        """发送通知。"""
        pass


class WebhookNotifier(BaseNotifier):
    """Webhook通知器。"""
    
    def __init__(self, webhook_url: str):
        self.webhook_url = webhook_url
        self.logger = get_logger("notifier.webhook")
    
    def send(self, notification: Notification) -> bool:
        try:
            import httpx
            payload = {
                "title": notification.title,
                "content": notification.content,
                "level": notification.level,
            }
            response = httpx.post(self.webhook_url, json=payload, timeout=10)
            return response.status_code == 200
        except Exception as e:
            self.logger.error(f"Webhook发送失败: {e}")
            return False


class DingTalkNotifier(BaseNotifier):
    """钉钉通知器。"""
    
    def __init__(self, webhook_url: str):
        self.webhook_url = webhook_url
        self.logger = get_logger("notifier.dingtalk")
    
    def send(self, notification: Notification) -> bool:
        try:
            import httpx
            payload = {
                "msgtype": "markdown",
                "markdown": {
                    "title": notification.title,
                    "text": f"## {notification.title}\n\n{notification.content}",
                },
            }
            response = httpx.post(self.webhook_url, json=payload, timeout=10)
            return response.status_code == 200
        except Exception as e:
            self.logger.error(f"钉钉发送失败: {e}")
            return False


class NotificationManager:
    """通知管理器。"""
    
    def __init__(self):
        self.notifiers: Dict[str, BaseNotifier] = {}
        self.logger = get_logger("notification_manager")
    
    def add_notifier(self, name: str, notifier: BaseNotifier) -> None:
        self.notifiers[name] = notifier
    
    def send(self, name: str, notification: Notification) -> bool:
        notifier = self.notifiers.get(name)
        if notifier:
            return notifier.send(notification)
        return False
    
    def send_all(self, notification: Notification) -> Dict[str, bool]:
        results = {}
        for name, notifier in self.notifiers.items():
            results[name] = notifier.send(notification)
        return results


_notification_manager: Optional[NotificationManager] = None


def get_notification_manager() -> NotificationManager:
    global _notification_manager
    if _notification_manager is None:
        _notification_manager = NotificationManager()
    return _notification_manager
