"""app/services/feedback_service.py 反馈服务确定性单测（sqlite 内存库 + 真实 ORM）。"""

import pytest

from app.core.database import DatabaseFactory
from app.core.exceptions import NotFoundException, ValidationException
from app.services.conversation_service import ConversationService
from app.services.feedback_service import FeedbackService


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


@pytest.fixture
def seeded_message(db):
    """创建一条测试消息并返回其 id。"""
    conv = ConversationService.create_conversation(user_id=1, title="测试对话")
    msg = ConversationService.add_message(conv["id"], "user", "请问奖学金怎么申请")
    return msg["id"]


class TestSubmitFeedback:
    def test_create(self, seeded_message):
        fb = FeedbackService.submit_feedback(
            message_id=seeded_message, user_id=1, rating=5, comment="很好"
        )
        assert fb["message_id"] == seeded_message
        assert fb["rating"] == 5
        assert fb["comment"] == "很好"
        assert fb["feedback_type"] == "rating"

    def test_update_existing(self, seeded_message):
        first = FeedbackService.submit_feedback(message_id=seeded_message, user_id=1, rating=3)
        second = FeedbackService.submit_feedback(
            message_id=seeded_message, user_id=1, rating=4, comment="补充"
        )
        assert second["id"] == first["id"]
        assert second["rating"] == 4
        assert second["comment"] == "补充"

    def test_invalid_rating_raises(self, seeded_message):
        with pytest.raises(ValidationException):
            FeedbackService.submit_feedback(message_id=seeded_message, rating=6)
        with pytest.raises(ValidationException):
            FeedbackService.submit_feedback(message_id=seeded_message, rating=0)

    def test_message_not_found(self, db):
        with pytest.raises(NotFoundException):
            FeedbackService.submit_feedback(message_id=9999, rating=5)


class TestGetFeedback:
    def test_get_by_message(self, seeded_message):
        FeedbackService.submit_feedback(message_id=seeded_message, user_id=1, rating=4)
        fb = FeedbackService.get_feedback_by_message(seeded_message)
        assert fb is not None and fb["rating"] == 4

    def test_get_by_message_none(self, db):
        assert FeedbackService.get_feedback_by_message(123) is None

    def test_statistics(self, seeded_message):
        ratings = [(101, 5, "很好"), (102, 5, None), (103, 3, None), (104, 4, "不错")]
        for user_id, rating, comment in ratings:
            FeedbackService.submit_feedback(
                message_id=seeded_message,
                user_id=user_id,
                rating=rating,
                comment=comment,
            )
        stats = FeedbackService.get_feedback_statistics()
        assert stats["total_count"] == 4
        assert stats["rating_count"] == 4
        assert stats["avg_rating"] == round((5 + 5 + 3 + 4) / 4, 2)
        assert stats["rating_distribution"] == {
            "1": 0,
            "2": 0,
            "3": 1,
            "4": 1,
            "5": 2,
        }
        assert stats["comment_count"] == 2

    def test_statistics_empty(self, db):
        stats = FeedbackService.get_feedback_statistics()
        assert stats["total_count"] == 0
        assert stats["avg_rating"] == 0
        assert stats["rating_distribution"] == {
            "1": 0,
            "2": 0,
            "3": 0,
            "4": 0,
            "5": 0,
        }

    def test_recent_feedbacks(self, seeded_message):
        for user_id in [201, 202, 203]:
            FeedbackService.submit_feedback(
                message_id=seeded_message,
                user_id=user_id,
                rating=5,
                comment=f"c{user_id}",
            )
        items = FeedbackService.get_recent_feedbacks(limit=2, offset=0)
        assert len(items) == 2
