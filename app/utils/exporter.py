"""数据导出模块。

提供数据导出功能：
- 对话导出
- 统计报表
- 知识库导出
"""

import json
import csv
import io
from typing import List, Dict, Any, Optional
from datetime import datetime

from ..core import get_logger, DatabaseFactory
from ..models import Conversation, Message, Feedback

logger = get_logger(__name__)


class DataExporter:
    """数据导出器。
    
    使用示例：
        exporter = DataExporter()
        json_data = exporter.export_conversations_json(user_id=1)
        csv_data = exporter.export_feedbacks_csv()
    """
    
    def __init__(self):
        """初始化导出器。"""
        self.logger = get_logger("exporter")
    
    def export_conversations_json(
        self,
        user_id: Optional[int] = None,
        include_messages: bool = True,
    ) -> str:
        """导出对话为JSON。
        
        Args:
            user_id: 用户ID（可选）
            include_messages: 是否包含消息
            
        Returns:
            JSON字符串
        """
        try:
            with DatabaseFactory.session_scope() as session:
                query = session.query(Conversation)
                if user_id:
                    query = query.filter(Conversation.user_id == user_id)
                
                conversations = query.all()
                
                data = []
                for conv in conversations:
                    conv_data = {
                        "id": conv.id,
                        "title": conv.title,
                        "created_at": conv.created_at.isoformat() if conv.created_at else None,
                        "updated_at": conv.updated_at.isoformat() if conv.updated_at else None,
                    }
                    
                    if include_messages:
                        messages = session.query(Message).filter(
                            Message.conversation_id == conv.id
                        ).order_by(Message.created_at).all()
                        
                        conv_data["messages"] = [
                            {
                                "id": msg.id,
                                "role": msg.role,
                                "content": msg.content,
                                "created_at": msg.created_at.isoformat() if msg.created_at else None,
                            }
                            for msg in messages
                        ]
                    
                    data.append(conv_data)
                
                return json.dumps(data, ensure_ascii=False, indent=2)
        except Exception as e:
            self.logger.error(f"导出对话失败: {e}")
            return "[]"
    
    def export_conversations_csv(
        self,
        user_id: Optional[int] = None,
    ) -> str:
        """导出对话为CSV。
        
        Args:
            user_id: 用户ID（可选）
            
        Returns:
            CSV字符串
        """
        try:
            with DatabaseFactory.session_scope() as session:
                query = session.query(Conversation)
                if user_id:
                    query = query.filter(Conversation.user_id == user_id)
                
                conversations = query.all()
                
                output = io.StringIO()
                writer = csv.writer(output)
                
                # 写入表头
                writer.writerow(["ID", "标题", "创建时间", "更新时间", "消息数"])
                
                # 写入数据
                for conv in conversations:
                    msg_count = session.query(Message).filter(
                        Message.conversation_id == conv.id
                    ).count()
                    
                    writer.writerow([
                        conv.id,
                        conv.title,
                        conv.created_at.isoformat() if conv.created_at else "",
                        conv.updated_at.isoformat() if conv.updated_at else "",
                        msg_count,
                    ])
                
                return output.getvalue()
        except Exception as e:
            self.logger.error(f"导出对话失败: {e}")
            return ""
    
    def export_feedbacks_csv(self) -> str:
        """导出反馈为CSV。
        
        Returns:
            CSV字符串
        """
        try:
            with DatabaseFactory.session_scope() as session:
                feedbacks = session.query(Feedback).all()
                
                output = io.StringIO()
                writer = csv.writer(output)
                
                # 写入表头
                writer.writerow(["ID", "消息ID", "用户ID", "评分", "评论", "类型", "创建时间"])
                
                # 写入数据
                for fb in feedbacks:
                    writer.writerow([
                        fb.id,
                        fb.message_id,
                        fb.user_id,
                        fb.rating,
                        fb.comment or "",
                        fb.feedback_type,
                        fb.created_at.isoformat() if fb.created_at else "",
                    ])
                
                return output.getvalue()
        except Exception as e:
            self.logger.error(f"导出反馈失败: {e}")
            return ""
    
    def export_statistics_json(self) -> str:
        """导出统计信息为JSON。
        
        Returns:
            JSON字符串
        """
        try:
            with DatabaseFactory.session_scope() as session:
                from sqlalchemy import func
                
                # 对话统计
                total_conversations = session.query(func.count(Conversation.id)).scalar()
                
                # 消息统计
                total_messages = session.query(func.count(Message.id)).scalar()
                user_messages = session.query(func.count(Message.id)).filter(
                    Message.role == "user"
                ).scalar()
                ai_messages = session.query(func.count(Message.id)).filter(
                    Message.role == "assistant"
                ).scalar()
                
                # 反馈统计
                total_feedbacks = session.query(func.count(Feedback.id)).scalar()
                avg_rating = session.query(func.avg(Feedback.rating)).scalar()
                
                stats = {
                    "export_time": datetime.now().isoformat(),
                    "conversations": {
                        "total": total_conversations,
                    },
                    "messages": {
                        "total": total_messages,
                        "user": user_messages,
                        "ai": ai_messages,
                    },
                    "feedbacks": {
                        "total": total_feedbacks,
                        "avg_rating": round(float(avg_rating), 2) if avg_rating else 0,
                    },
                }
                
                return json.dumps(stats, ensure_ascii=False, indent=2)
        except Exception as e:
            self.logger.error(f"导出统计失败: {e}")
            return "{}"


# 便捷函数
def export_conversations(user_id: Optional[int] = None, format: str = "json") -> str:
    """导出对话。"""
    exporter = DataExporter()
    if format == "csv":
        return exporter.export_conversations_csv(user_id)
    return exporter.export_conversations_json(user_id)


def export_feedbacks(format: str = "csv") -> str:
    """导出反馈。"""
    exporter = DataExporter()
    return exporter.export_feedbacks_csv()


def export_statistics() -> str:
    """导出统计。"""
    exporter = DataExporter()
    return exporter.export_statistics_json()
