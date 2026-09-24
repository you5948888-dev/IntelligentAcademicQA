"""app/memory/conversation_memory.py 多轮对话记忆确定性单测。"""

import pytest

from app.memory.conversation_memory import (
    ConversationContext,
    ConversationMemory,
    Message,
    add_message,
    get_context,
    get_key_info,
    resolve_references,
)


@pytest.fixture
def memory():
    """全新 ConversationMemory 实例。"""
    return ConversationMemory(max_short_term=3, max_tokens=100)


class TestMessage:
    def test_defaults(self):
        m = Message(role="user", content="你好")
        assert m.metadata == {}
        assert m.timestamp is not None


class TestConversationContext:
    def test_defaults(self):
        ctx = ConversationContext(conversation_id="c1")
        assert ctx.user_id is None
        assert ctx.messages == []
        assert ctx.mentioned_majors == []
        assert ctx.student_level is None
        assert ctx.created_at is not None


class TestGetOrCreateContext:
    def test_create_and_reuse(self, memory):
        ctx1 = memory.get_or_create_context("c1", user_id="u1")
        assert ctx1.user_id == "u1"
        assert memory.get_or_create_context("c1") is ctx1

    def test_multiple_conversations(self, memory):
        memory.get_or_create_context("c1")
        memory.get_or_create_context("c2")
        assert set(memory.conversations) == {"c1", "c2"}


class TestAddMessage:
    def test_add_and_short_term(self, memory):
        memory.add_message("c1", "user", "你好")
        memory.add_message("c1", "assistant", "你好呀")
        ctx = memory.conversations["c1"]
        assert len(ctx.messages) == 2
        assert list(memory.short_term) == ctx.messages

    def test_short_term_bounded(self, memory):
        # max_short_term=3 -> deque maxlen=6
        for i in range(10):
            memory.add_message("c1", "user", f"msg{i}")
        assert len(memory.short_term) == 6

    def test_extract_majors_deduplicated(self, memory):
        memory.add_message("c1", "user", "我想学人工智能和软件工程")
        memory.add_message("c1", "user", "人工智能方向怎么样")
        ctx = memory.conversations["c1"]
        assert ctx.mentioned_majors == ["人工智能", "软件工程"]

    def test_extract_student_level(self, memory):
        memory.add_message("c1", "user", "我是研究生，想了解毕业要求")
        ctx = memory.conversations["c1"]
        assert ctx.student_level == "graduate"

    def test_extract_topics(self, memory):
        memory.add_message("c1", "user", "培养方案和学分要求")
        ctx = memory.conversations["c1"]
        assert ctx.mentioned_topics == ["学分", "培养方案"]


class TestGetContextMessages:
    def test_recent_turns_limit(self, memory):
        for i in range(8):
            memory.add_message("c1", "user", f"q{i}")
            memory.add_message("c1", "assistant", f"a{i}")
        msgs = memory.get_context_messages("c1", max_turns=2)
        assert len(msgs) == 4  # 最近2轮 = 4条
        assert msgs[-1]["content"] == "a7"

    def test_get_context_string(self, memory):
        memory.add_message("c1", "user", "你好")
        memory.add_message("c1", "assistant", "嗨")
        assert memory.get_context_string("c1") == "用户: 你好\n助手: 嗨"

    def test_get_context_string_empty(self, memory):
        assert memory.get_context_string("c1") == ""


class TestGetKeyInfo:
    def test_key_info(self, memory):
        memory.add_message("c1", "user", "我是本科，计算机科学专业，想问培养方案")
        info = memory.get_key_info("c1")
        assert info["mentioned_majors"] == ["计算机科学"]
        assert info["student_level"] == "undergraduate"
        assert info["message_count"] == 1


class TestResolveReferences:
    def test_no_history_returns_query(self, memory):
        assert memory.resolve_references("它怎么样", "empty-conv") == "它怎么样"

    def test_replace_pronoun(self, memory):
        memory.add_message("c1", "user", "人工智能专业就业如何")
        memory.add_message("c1", "assistant", "前景不错")
        resolved = memory.resolve_references("它的就业前景呢", "c1")
        assert "人工智能专业" in resolved
        assert "它" not in resolved

    def test_replace_this_major(self, memory):
        memory.add_message("c1", "user", "软件工程专业好么")
        resolved = memory.resolve_references("这个专业的课程有哪些", "c1")
        assert "软件工程专业" in resolved

    def test_keep_query_when_no_entity(self, memory):
        memory.add_message("c1", "user", "今天天气怎么样")
        resolved = memory.resolve_references("那个问题是什么", "c1")
        assert resolved == "那个问题是什么"


class TestClearAndSummary:
    def test_clear_conversation(self, memory):
        memory.add_message("c1", "user", "你好")
        memory.clear_conversation("c1")
        assert "c1" not in memory.conversations
        assert len(memory.short_term) == 0

    def test_get_summary(self, memory):
        memory.add_message("c1", "user", "我是博士，关注奖学金")
        summary = memory.get_conversation_summary("c1")
        assert summary["conversation_id"] == "c1"
        assert summary["message_count"] == 1
        assert summary["student_level"] == "doctoral"
        assert "created_at" in summary


class TestCapacityBounds:
    def test_defaults_are_bounded(self):
        mem = ConversationMemory()
        assert mem.max_conversations == 100
        assert mem.max_messages_per_conversation == 50

    def test_conversations_evicted_fifo(self):
        mem = ConversationMemory(max_conversations=2)
        mem.add_message("c1", "user", "a")
        mem.add_message("c2", "user", "b")
        mem.add_message("c3", "user", "c")
        assert set(mem.conversations) == {"c2", "c3"}

    def test_existing_conversation_is_not_evicted(self):
        mem = ConversationMemory(max_conversations=2)
        mem.add_message("c1", "user", "a")
        mem.add_message("c2", "user", "b")
        mem.add_message("c1", "user", "c")
        assert set(mem.conversations) == {"c1", "c2"}

    def test_messages_truncated_oldest_first(self):
        mem = ConversationMemory(max_messages_per_conversation=4)
        for i in range(6):
            mem.add_message("c1", "user", f"m{i}")
        assert [m.content for m in mem.conversations["c1"].messages] == ["m2", "m3", "m4", "m5"]


class TestHistoryAndTurn:
    def test_get_history_normalizes_roles(self, memory):
        memory.add_message("c1", "user", "问题")
        memory.add_message("c1", "assistant", "回答")
        assert memory.get_history("c1") == [
            {"role": "user", "content": "问题"},
            {"role": "ai", "content": "回答"},
        ]

    def test_get_history_respects_max_turns(self, memory):
        for i in range(5):
            memory.record_turn("c1", f"q{i}", f"a{i}")
        history = memory.get_history("c1", max_turns=2)
        assert [item["content"] for item in history] == ["q3", "a3", "q4", "a4"]

    def test_get_history_empty_for_unknown_conversation(self, memory):
        assert memory.get_history("nope") == []

    def test_record_turn_appends_pair(self, memory):
        memory.record_turn("c1", "问题", "回答")
        assert memory.get_history("c1") == [
            {"role": "user", "content": "问题"},
            {"role": "ai", "content": "回答"},
        ]

    def test_record_turn_bounded_by_message_limit(self):
        mem = ConversationMemory(max_messages_per_conversation=4)
        for i in range(5):
            mem.record_turn("c1", f"q{i}", f"a{i}")
        assert [item["content"] for item in mem.get_history("c1", max_turns=10)] == [
            "q3",
            "a3",
            "q4",
            "a4",
        ]


class TestConvenienceFunctions:
    def test_add_and_get_context(self, monkeypatch):
        mem = ConversationMemory()
        monkeypatch.setattr("app.memory.conversation_memory.conversation_memory", mem)
        add_message("c1", "user", "请问学费多少")
        assert get_context("c1") == "用户: 请问学费多少"

    def test_resolve_and_get_key_info(self, monkeypatch):
        mem = ConversationMemory()
        monkeypatch.setattr("app.memory.conversation_memory.conversation_memory", mem)
        add_message("c1", "user", "物联网专业如何")
        assert "物联网专业" in resolve_references("这个专业好吗", "c1")
        info = get_key_info("c1")
        assert info["mentioned_majors"] == ["物联网"]
