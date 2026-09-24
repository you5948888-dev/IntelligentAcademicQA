"""app/services/conversation_service.py 对话服务确定性单测（sqlite 内存库 + 真实 ORM）。"""

import pytest

from app.core.database import DatabaseFactory
from app.core.exceptions import NotFoundException
from app.services.conversation_service import ConversationService


@pytest.fixture
def db(monkeypatch):
    """初始化 sqlite 内存库并建表，测试后重置。"""
    monkeypatch.setattr(DatabaseFactory, "_engine", None)
    monkeypatch.setattr(DatabaseFactory, "_session_factory", None)
    monkeypatch.setattr(DatabaseFactory, "_initialized", False)
    DatabaseFactory.initialize("sqlite:///:memory:")
    DatabaseFactory.create_tables()
    yield
    DatabaseFactory.close()
    monkeypatch.setattr(DatabaseFactory, "_engine", None)
    monkeypatch.setattr(DatabaseFactory, "_session_factory", None)
    monkeypatch.setattr(DatabaseFactory, "_initialized", False)


class TestCreateConversation:
    def test_create(self, db):
        conv = ConversationService.create_conversation(user_id=1, title="我的对话")
        assert conv["user_id"] == 1
        assert conv["title"] == "我的对话"
        assert conv["is_active"] is True
        assert conv["message_count"] == 0

    def test_create_default_title(self, db):
        conv = ConversationService.create_conversation()
        assert conv["title"] == "新对话"


class TestGetConversations:
    def test_list_only_active(self, db):
        conv = ConversationService.create_conversation(user_id=1)
        ConversationService.delete_conversation(conv["id"])
        items = ConversationService.get_conversations(user_id=1)
        assert all(c["is_active"] for c in items)
        assert items == []

    def test_filter_by_user(self, db):
        ConversationService.create_conversation(user_id=1)
        ConversationService.create_conversation(user_id=2)
        items = ConversationService.get_conversations(user_id=1)
        assert len(items) == 1
        assert items[0]["user_id"] == 1

    def test_limit_offset(self, db):
        for i in range(3):
            ConversationService.create_conversation(user_id=1, title=f"t{i}")
        items = ConversationService.get_conversations(user_id=1, limit=2, offset=0)
        assert len(items) == 2


class TestGetConversation:
    def test_get_with_messages(self, db):
        conv = ConversationService.create_conversation(user_id=1)
        ConversationService.add_message(conv["id"], "user", "你好")
        detail = ConversationService.get_conversation(conv["id"])
        assert detail["id"] == conv["id"]
        assert len(detail["messages"]) == 1

    def test_get_not_found(self, db):
        with pytest.raises(NotFoundException):
            ConversationService.get_conversation(9999)


class TestUpdateTitle:
    def test_update(self, db):
        conv = ConversationService.create_conversation(user_id=1, title="旧标题")
        updated = ConversationService.update_conversation_title(conv["id"], "新标题")
        assert updated["title"] == "新标题"

    def test_update_not_found(self, db):
        with pytest.raises(NotFoundException):
            ConversationService.update_conversation_title(9999, "x")


class TestDeleteConversation:
    def test_delete_soft(self, db):
        conv = ConversationService.create_conversation(user_id=1)
        assert ConversationService.delete_conversation(conv["id"]) is True
        # 软删除：is_active 置为 False，get_conversations 不再返回
        detail = ConversationService.get_conversation(conv["id"])
        assert detail["is_active"] is False
        assert ConversationService.get_conversations(user_id=1) == []

    def test_delete_not_found(self, db):
        with pytest.raises(NotFoundException):
            ConversationService.delete_conversation(9999)


class TestAddMessage:
    def test_add_user_and_assistant(self, db):
        conv = ConversationService.create_conversation(user_id=1)
        m1 = ConversationService.add_message(conv["id"], "user", "请问学费")
        m2 = ConversationService.add_message(conv["id"], "assistant", "学费如下")
        assert m1["role"] == "user"
        assert m2["role"] == "assistant"
        assert m1["conversation_id"] == conv["id"]

    def test_add_message_not_found(self, db):
        with pytest.raises(NotFoundException):
            ConversationService.add_message(9999, "user", "hi")

    def test_first_user_message_sets_title(self, db):
        conv = ConversationService.create_conversation(user_id=1)
        content = "这是一个超过二十个字符的用于测试标题截断的消息内容测试测试"
        ConversationService.add_message(conv["id"], "user", content)
        detail = ConversationService.get_conversation(conv["id"])
        assert detail["title"] == content[:20] + "..."

    def test_short_first_message_sets_full_title(self, db):
        conv = ConversationService.create_conversation(user_id=1)
        ConversationService.add_message(conv["id"], "user", "你好")
        detail = ConversationService.get_conversation(conv["id"])
        assert detail["title"] == "你好"


class TestGetMessages:
    def test_get_messages_ordered(self, db):
        conv = ConversationService.create_conversation(user_id=1)
        ConversationService.add_message(conv["id"], "user", "q1")
        ConversationService.add_message(conv["id"], "assistant", "a1")
        msgs = ConversationService.get_messages(conv["id"])
        assert [m["role"] for m in msgs] == ["user", "assistant"]

    def test_limit_offset(self, db):
        conv = ConversationService.create_conversation(user_id=1)
        for i in range(4):
            ConversationService.add_message(conv["id"], "user", f"q{i}")
        msgs = ConversationService.get_messages(conv["id"], limit=2, offset=1)
        assert len(msgs) == 2
        assert msgs[0]["content"] == "q1"
