"""对话服务模块。

提供对话管理功能：
- 创建对话
- 获取对话列表
- 获取对话详情
- 添加消息
- 获取消息历史
"""

import json
from typing import Optional, List
from datetime import datetime

from ..core import get_logger, ExceptionFactory, ErrorCode
from ..core.database import DatabaseFactory
from ..models import Conversation, Message

logger = get_logger(__name__)


class ConversationService:
    """对话服务类。"""
    
    @staticmethod
    def create_conversation(
        user_id: Optional[int] = None,
        title: str = "新对话",
    ) -> Conversation:
        """创建新对话。
        
        Args:
            user_id: 用户ID（可选）
            title: 对话标题
            
        Returns:
            创建的对话对象
        """
        try:
            with DatabaseFactory.session_scope() as session:
                conversation = Conversation(
                    user_id=user_id,
                    title=title,
                    is_active=True,
                )
                session.add(conversation)
                session.flush()
                
                # 返回字典（因为session会关闭）
                result = conversation.to_dict()
                logger.info(f"创建对话: {result['id']}")
                return result
        except Exception as e:
            logger.error(f"创建对话失败: {e}")
            raise ExceptionFactory.database_error(f"创建对话失败: {e}")
    
    @staticmethod
    def get_conversations(
        user_id: Optional[int] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> List[dict]:
        """获取对话列表。
        
        Args:
            user_id: 用户ID（可选，用于过滤）
            limit: 返回数量限制
            offset: 偏移量
            
        Returns:
            对话列表
        """
        try:
            with DatabaseFactory.session_scope() as session:
                query = session.query(Conversation).filter(Conversation.is_active == True)
                
                if user_id is not None:
                    query = query.filter(Conversation.user_id == user_id)
                
                conversations = query.order_by(Conversation.updated_at.desc()).offset(offset).limit(limit).all()
                
                return [conv.to_dict() for conv in conversations]
        except Exception as e:
            logger.error(f"获取对话列表失败: {e}")
            raise ExceptionFactory.database_error(f"获取对话列表失败: {e}")
    
    @staticmethod
    def get_conversation(conversation_id: int) -> dict:
        """获取对话详情。
        
        Args:
            conversation_id: 对话ID
            
        Returns:
            对话详情
        """
        try:
            with DatabaseFactory.session_scope() as session:
                conversation = session.query(Conversation).filter(
                    Conversation.id == conversation_id
                ).first()
                
                if conversation is None:
                    raise ExceptionFactory.not_found(
                        f"对话不存在: {conversation_id}",
                        ErrorCode.NOT_FOUND,
                    )
                
                return conversation.to_dict(include_messages=True)
        except Exception as e:
            if isinstance(e, Exception):
                raise
            logger.error(f"获取对话详情失败: {e}")
            raise ExceptionFactory.database_error(f"获取对话详情失败: {e}")
    
    @staticmethod
    def update_conversation_title(conversation_id: int, title: str) -> dict:
        """更新对话标题。
        
        Args:
            conversation_id: 对话ID
            title: 新标题
            
        Returns:
            更新后的对话
        """
        try:
            with DatabaseFactory.session_scope() as session:
                conversation = session.query(Conversation).filter(
                    Conversation.id == conversation_id
                ).first()
                
                if conversation is None:
                    raise ExceptionFactory.not_found(
                        f"对话不存在: {conversation_id}",
                        ErrorCode.NOT_FOUND,
                    )
                
                conversation.title = title
                session.flush()
                
                return conversation.to_dict()
        except Exception as e:
            if isinstance(e, Exception):
                raise
            logger.error(f"更新对话标题失败: {e}")
            raise ExceptionFactory.database_error(f"更新对话标题失败: {e}")
    
    @staticmethod
    def delete_conversation(conversation_id: int) -> bool:
        """删除对话（软删除）。
        
        Args:
            conversation_id: 对话ID
            
        Returns:
            是否成功
        """
        try:
            with DatabaseFactory.session_scope() as session:
                conversation = session.query(Conversation).filter(
                    Conversation.id == conversation_id
                ).first()
                
                if conversation is None:
                    raise ExceptionFactory.not_found(
                        f"对话不存在: {conversation_id}",
                        ErrorCode.NOT_FOUND,
                    )
                
                conversation.is_active = False
                session.flush()
                
                logger.info(f"删除对话: {conversation_id}")
                return True
        except Exception as e:
            if isinstance(e, Exception):
                raise
            logger.error(f"删除对话失败: {e}")
            raise ExceptionFactory.database_error(f"删除对话失败: {e}")
    
    @staticmethod
    def add_message(
        conversation_id: int,
        role: str,
        content: str,
        metadata: Optional[dict] = None,
    ) -> dict:
        """添加消息。
        
        Args:
            conversation_id: 对话ID
            role: 角色（user/assistant/system）
            content: 消息内容
            metadata: 额外元数据
            
        Returns:
            创建的消息
        """
        try:
            with DatabaseFactory.session_scope() as session:
                # 检查对话是否存在
                conversation = session.query(Conversation).filter(
                    Conversation.id == conversation_id
                ).first()
                
                if conversation is None:
                    raise ExceptionFactory.not_found(
                        f"对话不存在: {conversation_id}",
                        ErrorCode.NOT_FOUND,
                    )
                
                # 创建消息
                message = Message(
                    conversation_id=conversation_id,
                    role=role,
                    content=content,
                    metadata_json=json.dumps(metadata, ensure_ascii=False) if metadata else None,
                )
                session.add(message)
                
                # 更新对话的更新时间
                conversation.updated_at = datetime.utcnow()
                
                # 如果是用户的第一条消息，自动更新对话标题
                if role == "user":
                    message_count = session.query(Message).filter(
                        Message.conversation_id == conversation_id
                    ).count()
                    
                    if message_count == 0:
                        # 使用用户消息的前20个字符作为标题
                        title = content[:20] + "..." if len(content) > 20 else content
                        conversation.title = title
                
                session.flush()
                
                return message.to_dict()
        except Exception as e:
            if isinstance(e, Exception):
                raise
            logger.error(f"添加消息失败: {e}")
            raise ExceptionFactory.database_error(f"添加消息失败: {e}")
    
    @staticmethod
    def get_messages(
        conversation_id: int,
        limit: int = 100,
        offset: int = 0,
    ) -> List[dict]:
        """获取消息历史。
        
        Args:
            conversation_id: 对话ID
            limit: 返回数量限制
            offset: 偏移量
            
        Returns:
            消息列表
        """
        try:
            with DatabaseFactory.session_scope() as session:
                messages = session.query(Message).filter(
                    Message.conversation_id == conversation_id
                ).order_by(Message.created_at.asc()).offset(offset).limit(limit).all()
                
                return [msg.to_dict() for msg in messages]
        except Exception as e:
            logger.error(f"获取消息历史失败: {e}")
            raise ExceptionFactory.database_error(f"获取消息历史失败: {e}")
