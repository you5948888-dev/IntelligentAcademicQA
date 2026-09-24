"""app/services/recommendation_service.py 问题推荐服务确定性单测。"""

import pytest

from app.core.database import DatabaseFactory
from app.services.conversation_service import ConversationService
from app.services.recommendation_service import RecommendationService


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


class TestGetSimilarQuestions:
    def test_chinese_keywords(self):
        items = RecommendationService.get_similar_questions("如何申请奖学金", limit=3)
        assert len(items) == 3
        assert all("奖学金" in q for q in items)

    def test_no_keywords_returns_popular(self):
        items = RecommendationService.get_similar_questions("abc def", limit=2)
        assert items == RecommendationService.POPULAR_QUESTIONS[:2]


class TestGetRecommendations:
    def test_without_conversation_uses_popular(self, db):
        items = RecommendationService.get_recommendations(limit=3)
        assert items == RecommendationService.POPULAR_QUESTIONS[:3]

    def test_with_context_recommendations(self, db):
        conv = ConversationService.create_conversation(user_id=1)
        ConversationService.add_message(conv["id"], "user", "请问毕业学分要求")
        items = RecommendationService.get_recommendations(conversation_id=conv["id"], limit=5)
        assert any("学分" in q or "毕业" in q for q in items)

    def test_context_then_popular_fill(self, db):
        conv = ConversationService.create_conversation(user_id=1)
        ConversationService.add_message(conv["id"], "user", "如何申请奖学金")
        items = RecommendationService.get_recommendations(conversation_id=conv["id"], limit=5)
        assert len(items) == 5

    def test_exception_falls_back_to_popular(self, db, monkeypatch):
        def boom(conversation_id, limit):
            raise RuntimeError("db down")

        monkeypatch.setattr(
            RecommendationService, "_get_context_recommendations", staticmethod(boom)
        )
        items = RecommendationService.get_recommendations(conversation_id=1, limit=3)
        assert items == RecommendationService.POPULAR_QUESTIONS[:3]


class TestContextRecommendations:
    def test_empty_conversation(self, db):
        assert RecommendationService._get_context_recommendations(9999, 5) == []

    def test_keyword_rules(self, db):
        conv = ConversationService.create_conversation(user_id=1)
        ConversationService.add_message(conv["id"], "user", "毕业学分要求")
        ConversationService.add_message(conv["id"], "user", "计算机专业课程")
        items = RecommendationService._get_context_recommendations(conv["id"], 5)
        assert items

    def test_db_error_returns_empty(self, monkeypatch):
        class _Broken:
            @staticmethod
            def session_scope():
                raise RuntimeError("db down")

        monkeypatch.setattr("app.services.recommendation_service.DatabaseFactory", _Broken)
        assert RecommendationService._get_context_recommendations(1, 5) == []


class TestPopularQuestions:
    def test_empty_db_returns_preset(self, db):
        assert (
            RecommendationService._get_popular_questions(4)
            == (RecommendationService.POPULAR_QUESTIONS[:4])
        )

    def test_word_frequency_generation(self, db):
        conv = ConversationService.create_conversation(user_id=1)
        for q in ["学分怎么算", "学分要求", "专业培养方案", "论文格式要求"]:
            ConversationService.add_message(conv["id"], "user", q)
        items = RecommendationService._get_popular_questions(3)
        assert len(items) == 3

    def test_db_error_returns_preset(self, monkeypatch):
        class _Broken:
            @staticmethod
            def session_scope():
                raise RuntimeError("db down")

        monkeypatch.setattr("app.services.recommendation_service.DatabaseFactory", _Broken)
        assert (
            RecommendationService._get_popular_questions(2)
            == (RecommendationService.POPULAR_QUESTIONS[:2])
        )
