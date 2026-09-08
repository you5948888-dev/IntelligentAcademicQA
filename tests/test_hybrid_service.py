"""混合检索问题分析器 QueryAnalyzer 的纯规则单测（无检索/无 LLM，完全确定性）。"""

from app.retrieval.hybrid_service import QueryAnalyzer, RetrievalStrategy, analyze_query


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
