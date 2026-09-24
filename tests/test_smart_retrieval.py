"""app/services/smart_retrieval.py 智能检索服务确定性单测。"""

from types import SimpleNamespace

import pytest

from app.models.user_profile import StudentLevel, UserProfile
from app.services.smart_retrieval import SmartRetrievalService, smart_retrieve


class FakeVectorStore:
    """记录调用并按 k 截断的向量库桩。"""

    def __init__(self, docs):
        self.docs = docs
        self.calls = []

    def similarity_search(self, query, k=None, filter=None):
        self.calls.append({"query": query, "k": k, "filter": filter})
        return self.docs[:k]


def make_docs(n=3):
    return [
        SimpleNamespace(
            metadata={"source": f"doc{i}.pdf", "page": i},
            page_content=f"内容{i}",
        )
        for i in range(n)
    ]


@pytest.fixture
def service():
    vs = FakeVectorStore(make_docs())
    llm = SimpleNamespace(invoke=lambda *a, **k: "回答")
    return SmartRetrievalService(vs, llm), vs


class TestRetrieveStrategies:
    def test_simple(self, service):
        svc, vs = service
        result = svc.retrieve("毕业学分要求是什么")
        assert result["strategy"] == "simple"
        assert len(result["documents"]) == 3
        assert result["context"]["scenario"] is not None
        assert vs.calls[0]["k"] == 6

    def test_comparison(self, service):
        svc, vs = service
        result = svc.retrieve("对比人工智能和软件工程的区别")
        assert result["strategy"] == "comparison"
        assert result["entities"]
        # 每个实体单独检索
        assert len(vs.calls) == 2

    def test_comparison_dedup(self, service):
        svc, vs = service
        # 相同 source/page 的文档去重
        vs.docs = [
            SimpleNamespace(metadata={"source": "s1", "page": 1}, page_content="a"),
            SimpleNamespace(metadata={"source": "s1", "page": 1}, page_content="b"),
        ]
        result = svc.retrieve("对比专业A和专业B")
        assert len(result["documents"]) == 1

    def test_process(self, service):
        svc, vs = service
        result = svc.retrieve("如何申请转专业")
        assert result["strategy"] == "process"
        # 增强查询包含流程关键词
        assert "流程" in vs.calls[0]["query"] or "申请" in vs.calls[0]["query"]

    def test_personalized(self, service):
        svc, vs = service
        profile = UserProfile(
            user_id="u1",
            student_level=StudentLevel.UNDERGRADUATE,
            major="人工智能",
        )
        result = svc.retrieve("我适合哪些课程", user_profile=profile)
        assert result["strategy"] == "personalized"
        assert result["user_context"]["student_level"] == "undergraduate"
        assert result["user_context"]["major"] == "人工智能"
        # 增强查询包含层次与专业
        assert "本科" in vs.calls[0]["query"]
        assert "人工智能" in vs.calls[0]["query"]

    def test_decision_support(self, service):
        svc, vs = service
        result = svc.retrieve("请给一些选课建议")
        assert result["strategy"] == "decision_support"
        assert len(result["documents"]) <= 6

    def test_conversation_history_passed(self, service):
        svc, vs = service
        result = svc.retrieve("毕业要求", conversation_history=[{"role": "user"}])
        # 历史不改变策略，但上下文已设置
        assert result["strategy"] == "simple"

    def test_filters_in_context(self, service):
        svc, vs = service
        result = svc.retrieve("研究生培养方案如何查询")
        assert result["context"]["filters_applied"] is not None


class TestExtractComparisonEntities:
    def test_majors(self, service):
        svc, _ = service
        assert svc._extract_comparison_entities("对比人工智能和软件工程") == [
            "人工智能",
            "软件工程",
        ]

    def test_word_split_fallback(self, service):
        svc, _ = service
        entities = svc._extract_comparison_entities("文科专业 和 理科专业")
        assert entities

    def test_empty_fallback_to_query(self, service):
        svc, _ = service
        assert svc._extract_comparison_entities("x") == ["x"]


class TestSmartRetrieve:
    def test_without_user(self, service):
        svc, vs = service
        result = smart_retrieve("如何申请奖学金", vectorstore=vs, llm=object())
        assert result["strategy"] == "process"

    def test_with_user_id(self, monkeypatch, service):
        svc, vs = service
        profile = UserProfile(user_id="u9", major="计算机科学")

        class _Fake:
            @staticmethod
            def get_user_profile(user_id):
                assert user_id == "u9"
                return profile

        monkeypatch.setattr("app.models.user_profile.get_user_profile", _Fake.get_user_profile)
        result = smart_retrieve("我适合什么方向", user_id="u9", vectorstore=vs, llm=object())
        assert result["strategy"] == "personalized"
