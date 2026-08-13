"""记忆模块。

提供对话记忆功能：
- 短期记忆（当前对话）
- 长期记忆（历史对话、重要信息）
- 记忆检索
"""

import json
from typing import List, Dict, Any, Optional
from datetime import datetime
from dataclasses import dataclass, field
from collections import deque

from ..core import get_logger, get_config
from ..core.database import DatabaseFactory
from ..models import Message

logger = get_logger(__name__)


@dataclass
class MemoryItem:
    """记忆项。"""
    content: str
    role: str
    timestamp: datetime = field(default_factory=datetime.now)
    importance: float = 0.5  # 重要性分数 0-1
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "content": self.content,
            "role": self.role,
            "timestamp": self.timestamp.isoformat(),
            "importance": self.importance,
            "metadata": self.metadata,
        }


class ShortTermMemory:
    """短期记忆（当前对话）。
    
    使用滑动窗口保留最近的对话历史。
    """
    
    def __init__(self, max_size: int = 20):
        """初始化短期记忆。
        
        Args:
            max_size: 最大记忆数量
        """
        self.memory: deque[MemoryItem] = deque(maxlen=max_size)
        self.logger = get_logger("memory.short_term")
    
    def add(self, content: str, role: str, importance: float = 0.5) -> None:
        """添加记忆。"""
        item = MemoryItem(
            content=content,
            role=role,
            importance=importance,
        )
        self.memory.append(item)
        self.logger.debug(f"添加短期记忆: {role} - {content[:50]}...")
    
    def get_recent(self, n: int = 10) -> List[MemoryItem]:
        """获取最近的n条记忆。"""
        return list(self.memory)[-n:]
    
    def get_context(self, max_tokens: int = 2000) -> str:
        """获取上下文字符串。"""
        items = list(self.memory)
        
        # 从后往前，直到达到token限制
        context_items = []
        current_tokens = 0
        
        for item in reversed(items):
            item_tokens = self._estimate_tokens(item.content)
            if current_tokens + item_tokens > max_tokens:
                break
            context_items.append(item)
            current_tokens += item_tokens
        
        # 反转为正确顺序
        context_items.reverse()
        
        # 格式化
        lines = []
        for item in context_items:
            lines.append(f"{item.role}: {item.content}")
        
        return "\n".join(lines)
    
    def clear(self) -> None:
        """清空记忆。"""
        self.memory.clear()
    
    def to_list(self) -> List[Dict[str, Any]]:
        """转换为列表。"""
        return [item.to_dict() for item in self.memory]
    
    def _estimate_tokens(self, text: str) -> int:
        """估算token数。"""
        import re
        chinese = len(re.findall(r'[\u4e00-\u9fff]', text))
        other = len(text) - chinese
        return int(chinese * 1.5 + other / 4)


class LongTermMemory:
    """长期记忆（历史对话、重要信息）。
    
    使用数据库存储，支持检索。
    """
    
    def __init__(self, user_id: Optional[int] = None):
        """初始化长期记忆。
        
        Args:
            user_id: 用户ID
        """
        self.user_id = user_id
        self.logger = get_logger("memory.long_term")
    
    def add(
        self,
        content: str,
        role: str,
        conversation_id: Optional[int] = None,
        importance: float = 0.5,
        metadata: Dict[str, Any] = None,
    ) -> None:
        """添加长期记忆。
        
        重要的对话内容会自动存入长期记忆。
        """
        try:
            with DatabaseFactory.session_scope() as session:
                message = Message(
                    conversation_id=conversation_id or 0,
                    role=role,
                    content=content,
                    metadata_json=json.dumps({
                        "importance": importance,
                        "user_id": self.user_id,
                        **(metadata or {}),
                    }, ensure_ascii=False),
                )
                session.add(message)
                self.logger.debug(f"添加长期记忆: {content[:50]}...")
        except Exception as e:
            self.logger.error(f"添加长期记忆失败: {e}")
    
    def search(
        self,
        query: str,
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        """搜索长期记忆。
        
        基于关键词匹配搜索历史对话。
        """
        try:
            with DatabaseFactory.session_scope() as session:
                # 简单的关键词搜索
                messages = session.query(Message).filter(
                    Message.content.contains(query),
                    Message.role == "user",  # 只搜索用户消息
                ).order_by(
                    Message.created_at.desc()
                ).limit(limit).all()
                
                return [
                    {
                        "content": msg.content,
                        "role": msg.role,
                        "created_at": msg.created_at.isoformat() if msg.created_at else None,
                    }
                    for msg in messages
                ]
        except Exception as e:
            self.logger.error(f"搜索长期记忆失败: {e}")
            return []
    
    def get_recent_topics(self, limit: int = 10) -> List[str]:
        """获取最近的话题。"""
        try:
            with DatabaseFactory.session_scope() as session:
                messages = session.query(Message).filter(
                    Message.role == "user",
                ).order_by(
                    Message.created_at.desc()
                ).limit(limit).all()
                
                # 提取关键词作为话题
                topics = []
                for msg in messages:
                    # 简单提取：取前20个字符
                    topic = msg.content[:20] + "..." if len(msg.content) > 20 else msg.content
                    topics.append(topic)
                
                return topics
        except Exception as e:
            self.logger.error(f"获取话题失败: {e}")
            return []


class MemoryManager:
    """记忆管理器。
    
    统一管理短期记忆和长期记忆。
    
    使用示例：
        manager = MemoryManager(user_id=1)
        
        # 添加对话
        manager.add_message("什么是RAG？", "user")
        manager.add_message("RAG是检索增强生成...", "assistant")
        
        # 获取上下文
        context = manager.get_context()
        
        # 搜索历史
        results = manager.search("RAG")
    """
    
    def __init__(
        self,
        user_id: Optional[int] = None,
        conversation_id: Optional[int] = None,
        short_term_size: int = 20,
    ):
        """初始化记忆管理器。
        
        Args:
            user_id: 用户ID
            conversation_id: 对话ID
            short_term_size: 短期记忆大小
        """
        self.user_id = user_id
        self.conversation_id = conversation_id
        self.short_term = ShortTermMemory(max_size=short_term_size)
        self.long_term = LongTermMemory(user_id=user_id)
        self.logger = get_logger("memory.manager")
    
    def add_message(
        self,
        content: str,
        role: str,
        importance: float = None,
    ) -> None:
        """添加消息到记忆。
        
        Args:
            content: 消息内容
            role: 角色（user/assistant）
            importance: 重要性（默认自动计算）
        """
        # 计算重要性
        if importance is None:
            importance = self._calculate_importance(content, role)
        
        # 添加到短期记忆
        self.short_term.add(content, role, importance)
        
        # 如果重要，同时添加到长期记忆
        if importance >= 0.7:
            self.long_term.add(
                content=content,
                role=role,
                conversation_id=self.conversation_id,
                importance=importance,
            )
            self.logger.info(f"重要内容存入长期记忆: {content[:50]}...")
    
    def get_context(self, max_tokens: int = 2000) -> str:
        """获取对话上下文。"""
        return self.short_term.get_context(max_tokens)
    
    def get_recent_messages(self, n: int = 10) -> List[Dict[str, Any]]:
        """获取最近的消息。"""
        items = self.short_term.get_recent(n)
        return [
            {"role": item.role, "content": item.content}
            for item in items
        ]
    
    def search_history(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """搜索历史对话。"""
        return self.long_term.search(query, limit)
    
    def get_recent_topics(self, limit: int = 10) -> List[str]:
        """获取最近的话题。"""
        return self.long_term.get_recent_topics(limit)
    
    def clear_short_term(self) -> None:
        """清空短期记忆。"""
        self.short_term.clear()
    
    def _calculate_importance(self, content: str, role: str) -> float:
        """计算消息重要性。
        
        规则：
        - 用户问题：0.6
        - 包含关键词：+0.1
        - 长消息：+0.1
        """
        importance = 0.5
        
        if role == "user":
            importance = 0.6
        
        # 关键词加分
        important_keywords = ["重要", "记住", "不要忘", "学分", "毕业", "专业"]
        for keyword in important_keywords:
            if keyword in content:
                importance += 0.1
                break
        
        # 长消息加分
        if len(content) > 100:
            importance += 0.1
        
        return min(importance, 1.0)


# 全局记忆管理器实例
_memory_managers: Dict[str, MemoryManager] = {}


def get_memory_manager(
    user_id: Optional[int] = None,
    conversation_id: Optional[int] = None,
) -> MemoryManager:
    """获取记忆管理器实例。"""
    key = f"{user_id}_{conversation_id}"
    
    if key not in _memory_managers:
        _memory_managers[key] = MemoryManager(
            user_id=user_id,
            conversation_id=conversation_id,
        )
    
    return _memory_managers[key]
