"""
多轮对话记忆管理器

功能：
1. 短期记忆：当前对话上下文
2. 长期记忆：历史对话存储
3. 上下文压缩：避免token溢出
4. 指代消解：解决"它"、"这个"等指代
"""

import re
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List

from ..core import get_logger

logger = get_logger(__name__)


@dataclass
class Message:
    """消息"""

    role: str  # user / assistant / system
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ConversationContext:
    """对话上下文"""

    conversation_id: str
    user_id: str | None = None
    messages: List[Message] = field(default_factory=list)

    # 提取的关键信息
    mentioned_majors: List[str] = field(default_factory=list)
    mentioned_topics: List[str] = field(default_factory=list)
    student_level: str | None = None

    # 元数据
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)


class ConversationMemory:
    """对话记忆管理器"""

    def __init__(
        self,
        max_short_term: int = 10,
        max_tokens: int = 4000,
        max_conversations: int = 100,
        max_messages_per_conversation: int = 50,
    ):
        """初始化

        Args:
            max_short_term: 短期记忆最大轮数
            max_tokens: 上下文最大token数
            max_conversations: 全局会话数上限（超出后按 FIFO 淘汰最旧会话）
            max_messages_per_conversation: 单会话消息数上限（超出后截断最旧消息）
        """
        self.max_short_term = max_short_term
        self.max_tokens = max_tokens
        # 容量上限：长驻服务不能无限增长，超出即淘汰/截断最旧数据。
        self.max_conversations = max_conversations
        self.max_messages_per_conversation = max_messages_per_conversation

        # 对话上下文存储（dict 保持插入顺序，便于按 FIFO 淘汰最旧会话）
        self.conversations: Dict[str, ConversationContext] = {}

        # 短期记忆（当前对话）
        self.short_term: deque[Message] = deque(maxlen=max_short_term * 2)

        logger.info("对话记忆管理器初始化完成")

    def get_or_create_context(
        self, conversation_id: str, user_id: str | None = None
    ) -> ConversationContext:
        """获取或创建对话上下文"""
        if conversation_id not in self.conversations:
            if len(self.conversations) >= self.max_conversations:
                oldest = next(iter(self.conversations))
                del self.conversations[oldest]
                logger.debug(f"会话数达上限，淘汰最旧会话: {oldest}")
            self.conversations[conversation_id] = ConversationContext(
                conversation_id=conversation_id,
                user_id=user_id,
            )
        return self.conversations[conversation_id]

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        metadata: Dict[str, Any] | None = None,
    ) -> None:
        """添加消息"""
        context = self.get_or_create_context(conversation_id)

        message = Message(
            role=role,
            content=content,
            metadata=metadata or {},
        )

        context.messages.append(message)
        # 单会话消息数超限时截断最旧消息，保证历史长度有界。
        if len(context.messages) > self.max_messages_per_conversation:
            del context.messages[: len(context.messages) - self.max_messages_per_conversation]
        context.updated_at = datetime.now()

        # 添加到短期记忆
        self.short_term.append(message)

        # 提取关键信息
        self._extract_key_info(context, content)

        logger.debug(f"添加消息: {role} - {content[:50]}...")

    def get_context_messages(
        self, conversation_id: str, max_turns: int = 5
    ) -> List[Dict[str, str]]:
        """获取上下文消息（用于LLM）"""
        context = self.get_or_create_context(conversation_id)

        # 获取最近N轮对话
        recent_messages = context.messages[-max_turns * 2 :]

        return [{"role": msg.role, "content": msg.content} for msg in recent_messages]

    def get_context_string(self, conversation_id: str, max_turns: int = 5) -> str:
        """获取上下文字符串"""
        messages = self.get_context_messages(conversation_id, max_turns)

        if not messages:
            return ""

        lines = []
        for msg in messages:
            role_name = "用户" if msg["role"] == "user" else "助手"
            lines.append(f"{role_name}: {msg['content']}")

        return "\n".join(lines)

    def get_key_info(self, conversation_id: str) -> Dict[str, Any]:
        """获取关键信息"""
        context = self.get_or_create_context(conversation_id)

        return {
            "mentioned_majors": context.mentioned_majors,
            "mentioned_topics": context.mentioned_topics,
            "student_level": context.student_level,
            "message_count": len(context.messages),
        }

    def _extract_key_info(self, context: ConversationContext, content: str) -> None:
        """提取关键信息"""
        import re

        # 提取专业
        major_pattern = r"(人工智能|计算机科学|软件工程|数据科学|信息安全|网络工程|物联网)"
        majors = re.findall(major_pattern, content)
        for major in majors:
            if major not in context.mentioned_majors:
                context.mentioned_majors.append(major)

        # 提取学生层次
        level_keywords = {
            "本科": "undergraduate",
            "研究生": "graduate",
            "硕士": "graduate",
            "博士": "doctoral",
            "专升本": "college_upgrade",
        }
        for keyword, level in level_keywords.items():
            if keyword in content:
                context.student_level = level
                break

        # 提取主题关键词
        topic_keywords = ["学分", "培养方案", "课程", "毕业", "奖学金", "选课", "论文"]
        for keyword in topic_keywords:
            if keyword in content and keyword not in context.mentioned_topics:
                context.mentioned_topics.append(keyword)

    def resolve_references(self, query: str, conversation_id: str) -> str:
        """消解指代词"""
        context = self.get_or_create_context(conversation_id)

        # 如果没有历史，直接返回
        if not context.messages:
            return query

        # 指代词映射
        reference_patterns = {
            r"它": None,
            r"这个专业": None,
            r"该专业": None,
            r"前者": None,
            r"后者": None,
        }

        # 从历史中提取最近的实体
        last_entities = []
        for msg in reversed(context.messages[-4:]):
            content = msg.content
            entities = re.findall(r"[\u4e00-\u9fff]{2,}专业", content)
            last_entities.extend(entities)

        if last_entities:
            last_entity = last_entities[0]

            # 替换指代词
            for pattern in reference_patterns:
                if re.search(pattern, query):
                    query = re.sub(pattern, last_entity, query)
                    logger.info(f"指代消解: {pattern} -> {last_entity}")
                    break

        return query

    def get_history(self, conversation_id: str, max_turns: int = 5) -> List[Dict[str, str]]:
        """获取可直接喂给检索/生成链路的历史消息。

        与 get_context_messages 的区别：角色按主链路约定归一为 user / ai，
        并按时间正序返回，末尾即最近一轮。

        Args:
            conversation_id: 会话ID
            max_turns: 最多返回多少轮（一轮含 user + ai 两条）

        Returns:
            形如 [{"role": "user", "content": ...}, {"role": "ai", "content": ...}]
        """
        context = self.get_or_create_context(conversation_id)
        recent = context.messages[-max_turns * 2 :]

        history = []
        for msg in recent:
            role = "user" if msg.role == "user" else "ai"
            history.append({"role": role, "content": msg.content})
        return history

    def record_turn(self, conversation_id: str, query: str, answer: str) -> None:
        """记录一轮完整问答（用户问题 + 模型回答）。

        主问答链路在流式输出结束后调用，使下一轮问题可以理解上下文。
        """
        self.add_message(conversation_id, "user", query)
        self.add_message(conversation_id, "ai", answer)

    def clear_conversation(self, conversation_id: str) -> None:
        """清空对话"""
        if conversation_id in self.conversations:
            del self.conversations[conversation_id]
        self.short_term.clear()
        logger.info(f"清空对话: {conversation_id}")

    def clear_all(self) -> None:
        """清空全部会话（全局重置）。"""
        self.conversations.clear()
        self.short_term.clear()
        logger.info("已清空全部会话记忆")

    def get_conversation_summary(self, conversation_id: str) -> Dict[str, Any]:
        """获取对话摘要"""
        context = self.get_or_create_context(conversation_id)

        return {
            "conversation_id": conversation_id,
            "message_count": len(context.messages),
            "mentioned_majors": context.mentioned_majors,
            "mentioned_topics": context.mentioned_topics,
            "student_level": context.student_level,
            "created_at": context.created_at.isoformat(),
            "updated_at": context.updated_at.isoformat(),
        }


# 全局实例
conversation_memory = ConversationMemory()

# 内存态会话历史的容量上限（与 ConversationMemory 默认值一致）：
# 会话数超限淘汰最旧会话，单会话消息超限截断最旧消息，避免长期运行内存无限增长。
MAX_CONVERSATIONS = 100
MAX_CONVERSATION_MESSAGES = 50


def trim_session_history(
    histories: dict[int, list[dict]],
    conversation_id: int,
    max_conversations: int = MAX_CONVERSATIONS,
    max_messages: int = MAX_CONVERSATION_MESSAGES,
) -> list[dict]:
    """取某会话历史并施加容量上限：会话数超限淘汰最旧会话，单会话超限截断最旧消息。"""

    if conversation_id not in histories and len(histories) >= max_conversations:
        histories.pop(next(iter(histories)))
    history = histories.setdefault(conversation_id, [])
    if len(history) > max_messages:
        del history[: len(history) - max_messages]
    return history


# 便捷函数
def add_message(conversation_id: str, role: str, content: str, metadata: Dict | None = None):
    """添加消息"""
    conversation_memory.add_message(conversation_id, role, content, metadata)


def get_context(conversation_id: str, max_turns: int = 5) -> str:
    """获取上下文"""
    return conversation_memory.get_context_string(conversation_id, max_turns)


def resolve_references(query: str, conversation_id: str) -> str:
    """消解指代"""
    return conversation_memory.resolve_references(query, conversation_id)


def get_key_info(conversation_id: str) -> Dict[str, Any]:
    """获取关键信息"""
    return conversation_memory.get_key_info(conversation_id)
