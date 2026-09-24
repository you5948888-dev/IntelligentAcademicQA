"""混合检索问题分析器 QueryAnalyzer 的纯规则单测（无检索/无 LLM，完全确定性）。"""

from app.retrieval.hybrid_service import (
    HybridRetrievalService,
    QueryAnalyzer,
    RetrievalStrategy,
    analyze_query,
    hybrid_retrieve,
)


def test_analyze_returns_shape():
    analysis = QueryAnalyzer.analyze("人工智能有哪些课程")
    assert {"strategy", "entities", "intent", "confidence"} <= set(analysis)
    assert analysis["strategy"] in {"rag", "kg", "hybrid"}


def test_entity_extraction():
    assert QueryAnalyzer._extract_entities("人工智能和机器学习的关系") == [
        "人工智能",
        "机器学习",
    ]
    assert QueryAnalyzer._extract_entities("完全无关的问题") == []


def test_intent_detection():
    assert QueryAnalyzer._detect_intent("对比人工智能和软件工程") == "compare"
    assert QueryAnalyzer._detect_intent("推荐一个专业") == "recommend"
    assert QueryAnalyzer._detect_intent("报到流程是什么") == "query"


def test_strategy_compare_with_two_entities_is_hybrid():
    strategy = QueryAnalyzer._select_strategy(
        "人工智能和软件工程的区别", ["人工智能", "软件工程"], False, False, "compare"
    )
    assert strategy == RetrievalStrategy.HYBRID


def test_strategy_recommend_is_hybrid():
    assert (
        QueryAnalyzer._select_strategy("推荐专业", [], False, False, "recommend")
        == RetrievalStrategy.HYBRID
    )


def test_strategy_entity_with_kg_keyword_is_kg():
    # 有实体 + 知识图谱关键词（“课程”）→ 知识图谱。
    assert (
        QueryAnalyzer._select_strategy("人工智能有哪些课程", ["人工智能"], True, False, "query")
        == RetrievalStrategy.KNOWLEDGE_GRAPH
    )


def test_strategy_rag_keyword_is_rag():
    assert (
        QueryAnalyzer._select_strategy("报到流程是什么", [], False, True, "query")
        == RetrievalStrategy.RAG
    )


def test_strategy_default_is_rag():
    assert (
        QueryAnalyzer._select_strategy("随便问问", [], False, False, "query")
        == RetrievalStrategy.RAG
    )


def test_confidence_monotonic_and_capped():
    assert QueryAnalyzer._calculate_confidence([], False, False) == 0.5
    assert QueryAnalyzer._calculate_confidence(["人工智能"], True, True) > 0.5
    # 全量证据也不超过 1.0。
    assert QueryAnalyzer._calculate_confidence(["人工智能", "机器学习"], True, True) <= 1.0


def test_analyze_query_end_to_end():
    analysis = analyze_query("人工智能有哪些课程")
    assert analysis["entities"] == ["人工智能"]
    assert analysis["strategy"] == RetrievalStrategy.KNOWLEDGE_GRAPH
    assert 0.5 <= analysis["confidence"] <= 1.0


class TestHybridRetrievalService:
    def test_init_stores_deps(self):
        service = HybridRetrievalService(vectorstore="vs", llm="llm")
        assert service.vectorstore == "vs"
        assert service.llm == "llm"
        assert isinstance(service.analyzer, QueryAnalyzer)

    def test_retrieve_dispatch_kg(self, monkeypatch):
        service = HybridRetrievalService()
        analysis = {
            "strategy": RetrievalStrategy.KNOWLEDGE_GRAPH,
            "entities": ["人工智能"],
            "intent": "query",
            "confidence": 0.8,
        }
        monkeypatch.setattr(service.analyzer, "analyze", lambda q: analysis)
        monkeypatch.setattr(
            service, "_kg_retrieve", lambda q, e, a: {"strategy": "knowledge_graph", "results": []}
        )
        result = service.retrieve("人工智能课程")
        assert result["strategy"] == "knowledge_graph"

    def test_retrieve_dispatch_hybrid(self, monkeypatch):
        service = HybridRetrievalService()
        analysis = {
            "strategy": RetrievalStrategy.HYBRID,
            "entities": ["人工智能"],
            "intent": "compare",
            "confidence": 0.8,
        }
        monkeypatch.setattr(service.analyzer, "analyze", lambda q: analysis)
        monkeypatch.setattr(
            service, "_hybrid_retrieve", lambda q, e, a: {"strategy": "hybrid", "results": []}
        )
        result = service.retrieve("对比专业")
        assert result["strategy"] == "hybrid"

    def test_retrieve_dispatch_rag(self, monkeypatch):
        service = HybridRetrievalService()
        analysis = {
            "strategy": RetrievalStrategy.RAG,
            "entities": [],
            "intent": "query",
            "confidence": 0.5,
        }
        monkeypatch.setattr(service.analyzer, "analyze", lambda q: analysis)
        monkeypatch.setattr(
            service, "_rag_retrieve", lambda q, a: {"strategy": "rag", "results": []}
        )
        result = service.retrieve("报到流程")
        assert result["strategy"] == "rag"


class TestKgRetrieve:
    def test_compare_intent(self, monkeypatch):
        from app.retrieval import hybrid_service

        service = HybridRetrievalService()
        monkeypatch.setattr(hybrid_service, "compare_majors", lambda a, b: f"{a} vs {b}")
        result = service._kg_retrieve("对比", ["人工智能", "软件工程"], {"intent": "compare"})
        assert result["strategy"] == "knowledge_graph"
        assert result["results"][0]["type"] == "comparison"
        assert result["results"][0]["content"] == "人工智能 vs 软件工程"

    def test_recommend_intent(self, monkeypatch):
        from app.retrieval import hybrid_service

        service = HybridRetrievalService()
        monkeypatch.setattr(hybrid_service, "recommend_courses", lambda major: ["课A", "课B"])
        result = service._kg_retrieve("推荐课程", ["人工智能"], {"intent": "recommend"})
        assert result["results"][0]["type"] == "recommendation"
        assert result["results"][0]["content"] == ["课A", "课B"]

    def test_recommend_without_entity(self, monkeypatch):
        service = HybridRetrievalService()
        result = service._kg_retrieve("推荐", [], {"intent": "recommend"})
        assert result["results"] == []

    def test_ordinary_intent(self, monkeypatch):
        from app.retrieval import hybrid_service

        service = HybridRetrievalService()
        monkeypatch.setattr(hybrid_service, "get_major_info", lambda m: {"name": m, "college": "x"})
        result = service._kg_retrieve("介绍", ["人工智能"], {"intent": "query"})
        assert result["results"][0]["type"] == "major_info"
        assert result["results"][0]["content"]["name"] == "人工智能"

    def test_ordinary_skips_unknown_entity(self, monkeypatch):
        from app.retrieval import hybrid_service

        service = HybridRetrievalService()
        monkeypatch.setattr(hybrid_service, "get_major_info", lambda m: {"error": "未知专业"})
        result = service._kg_retrieve("介绍", ["不存在专业"], {"intent": "query"})
        assert result["results"] == []


class TestRagAndHybridRetrieve:
    def test_rag_retrieve(self):
        service = HybridRetrievalService()
        result = service._rag_retrieve("报到流程", {"strategy": "rag"})
        assert result == {"strategy": "rag", "results": [], "query": "报到流程"}

    def test_hybrid_retrieve_fuses(self, monkeypatch):
        service = HybridRetrievalService()
        monkeypatch.setattr(
            service, "_kg_retrieve", lambda q, e, a: {"strategy": "knowledge_graph", "results": []}
        )
        monkeypatch.setattr(
            service, "_rag_retrieve", lambda q, a: {"strategy": "rag", "results": []}
        )
        result = service._hybrid_retrieve("对比", ["人工智能"], {"intent": "compare"})
        assert result["strategy"] == "hybrid"
        assert result["kg_results"]["strategy"] == "knowledge_graph"
        assert result["rag_results"]["strategy"] == "rag"
        assert result["entities"] == ["人工智能"]


class TestHybridRetrieveConvenience:
    def test_delegates_to_service(self, monkeypatch):
        captured = {}

        def fake_retrieve(self, query, **kwargs):
            captured["query"] = query
            captured["kwargs"] = kwargs
            return {"ok": True}

        monkeypatch.setattr(HybridRetrievalService, "retrieve", fake_retrieve)
        result = hybrid_retrieve("人工智能有哪些课程", top_k=5)
        assert result == {"ok": True}
        assert captured["query"] == "人工智能有哪些课程"
        assert captured["kwargs"] == {"top_k": 5}
