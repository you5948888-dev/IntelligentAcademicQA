"""retrieval/pipeline.py RAG 检索与生成主流程确定性单测。

检索原语（改写/意图/向量库/多路召回/重排）全部桩注入：不连 Chroma、不调模型、
不加载 reranker，只验证主流程的编排逻辑与分支收敛。
"""

from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from retrieval import pipeline

# `apply_program_scope_filter` 的桩返回值：普通本科查询排除专升本培养方案。
SCOPE_FILTER = {"college": {"$ne": "专升本"}}
INTENT = {"intent": "curriculum_lookup", "retrieval_focus": "none"}

EVIDENCE = Document(
    page_content="人工智能专业最低毕业学分要求为160学分，含必修与选修模块。",
    metadata={
        "college": "计算机学院",
        "major": "人工智能",
        "source_file": "a.pdf",
        "page": 1,
    },
)


def _doc(content: str, **meta) -> Document:
    metadata = {"source_file": "x.pdf", "page": 1}
    metadata.update(meta)
    return Document(page_content=content, metadata=metadata)


@pytest.fixture
def stub(monkeypatch):
    """替换主流程的全部外部依赖，返回可断言的调用记录。"""
    records: dict[str, list] = {}
    hits = [{"document": EVIDENCE, "final_score": 0.9, "score_breakdown": ["hybrid 召回"]}]

    def recorder(name, value):
        def fake(*args, **kwargs):
            records.setdefault(name, []).append({"args": args, "kwargs": kwargs})
            return value

        return fake

    for name, value in {
        "get_llm": "STUB_LLM",
        "rephrase_query_cached": "改写后问题",
        "classify_intent_cached": INTENT,
        "extract_major_filter": None,
        "apply_program_scope_filter": SCOPE_FILTER,
        "get_vectorstore": "VECTORSTORE",
        "generate_multi_queries_cached": ["改写后问题"],
        "generate_hyde_document_cached": "",
        "detect_query_hints": {"is_comparison": False, "mentioned_majors": []},
        "build_comparison_queries": [("改写后问题", SCOPE_FILTER)],
        "advanced_hybrid_search": hits,
        "fetch_documents": [],
        "bm25_search": [],
        "deduplicate_documents": [EVIDENCE],
        "rerank_documents": [EVIDENCE],
        "lexical_overlap_score": 0.5,
    }.items():
        monkeypatch.setattr(pipeline, name, recorder(name, value))

    return SimpleNamespace(records=records, hits=hits, documents=[EVIDENCE])


class TestGetLlm:
    def test_builds_llm_from_factory(self, monkeypatch):
        monkeypatch.setattr(
            pipeline, "get_llm_config", lambda: {"name": "qwen3-32b", "model_id": "internal-32b"}
        )
        monkeypatch.setattr(pipeline, "create_llm", lambda: "LLM")

        assert pipeline.get_llm() == "LLM"


class TestRetrieveDocuments:
    def test_creates_llm_when_absent(self, stub):
        pipeline.retrieve_documents({"query": "学分要求", "history": []}, llm=None)

        assert len(stub.records["get_llm"]) == 1
        assert stub.records["rephrase_query_cached"][0]["args"][1] == "STUB_LLM"

    def test_reuses_injected_llm(self, stub):
        pipeline.retrieve_documents({"query": "学分要求"}, llm="MY_LLM")

        assert "get_llm" not in stub.records
        assert stub.records["rephrase_query_cached"][0]["args"][1] == "MY_LLM"

    def test_returns_documents_sources_and_debug(self, stub):
        result = pipeline.retrieve_documents({"query": "学分要求"}, llm="LLM")

        assert set(result) == {"documents", "sources", "debug"}
        assert result["documents"] == stub.documents
        assert result["sources"][0]["source_file"] == "a.pdf"
        assert result["sources"][0]["major"] == "人工智能"

        debug = result["debug"]
        assert debug["original_query"] == "学分要求"
        assert debug["rewritten_query"] == "改写后问题"
        assert debug["intent"] == INTENT
        assert debug["where_filter"] == SCOPE_FILTER
        assert debug["queries_used"] == ["改写后问题"]
        assert debug["hyde_document"] == ""
        assert debug["search_type"] == "hybrid"
        assert debug["hybrid_hits"][0]["final_score"] == 0.9
        assert debug["hybrid_hits"][0]["source_file"] == "a.pdf"

    def test_hybrid_recall_receives_filter_and_base_k(self, stub):
        pipeline.retrieve_documents({"query": "学分要求"}, llm="LLM", options={"top_k": 6})

        args = stub.records["advanced_hybrid_search"][0]["args"]
        assert args[0] == "VECTORSTORE"
        assert args[1] == "改写后问题"
        assert args[2] == SCOPE_FILTER
        assert args[3] == 6
        assert args[4] == INTENT

    @pytest.mark.parametrize(
        ("top_k", "expected_base", "expected_requested"),
        [(1, 4, 1), (6, 6, 6), (12, 12, 12), (99, 12, 99), (0, 6, 6), ("8", 8, 8)],
    )
    def test_top_k_clamped_to_supported_range(self, stub, top_k, expected_base, expected_requested):
        pipeline.retrieve_documents({"query": "q"}, llm="LLM", options={"top_k": top_k})

        assert stub.records["advanced_hybrid_search"][0]["args"][3] == expected_base
        assert stub.records["rerank_documents"][0]["kwargs"] == {"top_k": expected_requested}

    def test_multi_query_and_hyde_can_be_disabled(self, stub):
        pipeline.retrieve_documents(
            {"query": "q"}, llm="LLM", options={"multi_query": False, "hyde": False}
        )

        assert stub.records["generate_multi_queries_cached"][0]["args"][2] is False
        assert stub.records["generate_hyde_document_cached"][0]["args"][2] is False
        assert len(stub.records["advanced_hybrid_search"]) == 1

    def test_hyde_document_joins_recall_queries(self, stub, monkeypatch):
        monkeypatch.setattr(
            pipeline, "generate_hyde_document_cached", lambda query, llm, enabled: "假设答案摘要"
        )

        pipeline.retrieve_documents({"query": "q"}, llm="LLM")

        queries = [item["args"][1] for item in stub.records["advanced_hybrid_search"]]
        assert queries == ["改写后问题", "假设答案摘要"]

    def test_similarity_mode_builds_scored_debug_candidates(self, stub, monkeypatch):
        fetch_calls: list[tuple] = []

        def fetch(*args, **kwargs):
            fetch_calls.append(args)
            return stub.documents

        monkeypatch.setattr(pipeline, "fetch_documents", fetch)

        result = pipeline.retrieve_documents(
            {"query": "q"}, llm="LLM", options={"search_type": "similarity"}
        )

        assert "advanced_hybrid_search" not in stub.records
        assert fetch_calls[0][3] == "similarity"
        assert fetch_calls[0][4] == 6

        hit = result["debug"]["hybrid_hits"][0]
        assert hit["vector_score"] is None
        assert hit["bm25_score"] is None
        assert hit["lexical_score"] == 0.5
        assert hit["score_breakdown"] == ["similarity 召回"]

    @pytest.mark.parametrize(
        ("focus", "expected_filter"),
        [
            ("diverse", SCOPE_FILTER),
            ("handbook", {"college": {"$eq": "全校通用"}}),
            ("uploaded", {"college": {"$eq": "用户上传"}}),
        ],
    )
    def test_intent_focus_adds_targeted_recall(self, stub, monkeypatch, focus, expected_filter):
        monkeypatch.setattr(
            pipeline,
            "classify_intent_cached",
            lambda query, llm: dict(INTENT, retrieval_focus=focus),
        )

        pipeline.retrieve_documents({"query": "q"}, llm="LLM")

        args = stub.records["fetch_documents"][0]["args"]
        assert args[1] == "改写后问题"
        assert args[2] == expected_filter
        assert args[3] == "similarity"
        assert args[4] == 6

    def test_comparison_expands_recall_and_targets_each_major(self, stub, monkeypatch):
        monkeypatch.setattr(
            pipeline,
            "detect_query_hints",
            lambda query: {"is_comparison": True, "mentioned_majors": ["计算机", "软件工程"]},
        )
        monkeypatch.setattr(
            pipeline,
            "build_comparison_queries",
            lambda query, majors: [
                (f"{query}-{majors[0]}", {"major": {"$eq": "计算机科学与技术"}}),
                (f"{query}-{majors[1]}", {"major": {"$eq": "软件工程"}}),
            ],
        )

        pipeline.retrieve_documents({"query": "对比计算机与软件工程"}, llm="LLM")

        # 对比问题按专业拆成两路召回。
        assert len(stub.records["advanced_hybrid_search"]) == 2
        # 定向召回：两个专业各补一次相似度检索和一次 BM25 关键词检索。
        assert len(stub.records["fetch_documents"]) == 2
        assert len(stub.records["bm25_search"]) == 2

        assert stub.records["fetch_documents"][0]["args"][1] == "计算机 最低毕业学分/学分要求"
        assert stub.records["bm25_search"][0]["args"][0] == "计算机 最低毕业学分/学分要求"
        assert stub.records["bm25_search"][0]["args"][2] == 3

        # 专业关键词被归一化为真实专业名后再做过滤。
        major_filters = [item["args"][1] for item in stub.records["apply_program_scope_filter"]]
        assert major_filters[1:] == [
            {"major": {"$eq": "计算机科学与技术"}},
            {"major": {"$eq": "软件工程"}},
        ]

    def test_comparison_limits_to_three_majors_and_skips_unknown(self, stub, monkeypatch):
        monkeypatch.setattr(
            pipeline,
            "detect_query_hints",
            lambda query: {
                "is_comparison": True,
                "mentioned_majors": ["虚构学科", "软件工程", "人工智能", "会计学"],
            },
        )
        monkeypatch.setattr(
            pipeline, "build_comparison_queries", lambda query, majors: [(query, SCOPE_FILTER)]
        )

        pipeline.retrieve_documents({"query": "q"}, llm="LLM")

        # 只处理前 3 个专业，且不在 MAJOR_KEYWORD_MAP 中的专业直接跳过。
        assert len(stub.records["fetch_documents"]) == 2
        assert stub.records["fetch_documents"][0]["args"][1].startswith("软件工程")
        assert stub.records["fetch_documents"][1]["args"][1].startswith("人工智能")


class TestRerankAndTruncation:
    def test_dedup_then_rerank(self, stub):
        pipeline.retrieve_documents({"query": "q"}, llm="LLM", options={"top_k": 4})

        assert stub.records["deduplicate_documents"][0]["args"][0] == stub.documents
        rerank = stub.records["rerank_documents"][0]
        assert rerank["args"][0] == "改写后问题"
        assert rerank["args"][1] == stub.documents
        assert rerank["kwargs"] == {"top_k": 4}

    def test_rerank_disabled_truncates_to_requested_k(self, stub, monkeypatch):
        docs = [_doc(f"第{i}条证据内容足够长以满足长度要求", page=i) for i in range(3)]
        monkeypatch.setattr(pipeline, "deduplicate_documents", lambda documents: docs)

        result = pipeline.retrieve_documents(
            {"query": "q"}, llm="LLM", options={"top_k": 2, "rerank": False}
        )

        assert "rerank_documents" not in stub.records
        assert result["documents"] == docs[:2]

    def test_empty_evidence_skips_rerank(self, stub, monkeypatch):
        monkeypatch.setattr(pipeline, "deduplicate_documents", lambda documents: [])

        result = pipeline.retrieve_documents({"query": "q"}, llm="LLM")

        assert "rerank_documents" not in stub.records
        assert result["documents"] == []
        assert result["sources"] == []


class TestBuildRagPrompt:
    def test_constrains_answer_to_evidence(self):
        prompt = pipeline.build_rag_prompt()

        assert set(prompt.input_variables) == {"history", "context", "query"}
        template = prompt.template
        assert "华北水利水电大学" in template
        assert "根据现有材料无法确定" in template
        assert "【参考材料】" in template

    def test_renders_all_placeholders(self):
        rendered = pipeline.build_rag_prompt().format(
            history="user：你好", context="【证据 1】", query="学分要求"
        )

        assert "user：你好" in rendered
        assert "【证据 1】" in rendered
        assert "学分要求" in rendered


class TestGetRagChain:
    def test_creates_llm_when_absent(self, stub):
        chain = pipeline.get_rag_chain({"documents": []})

        assert len(stub.records["get_llm"]) == 1
        assert chain is not None

    def test_invoke_formats_context_history_and_query(self):
        captured: dict[str, str] = {}

        def capture(prompt_value):
            captured["text"] = prompt_value.to_string()
            return "最终答案"

        chain = pipeline.get_rag_chain(
            {"documents": [EVIDENCE, _doc("太短")]}, llm=RunnableLambda(capture)
        )

        result = chain.invoke(
            {"query": "人工智能学分要求", "history": [{"role": "user", "content": "你好"}]}
        )

        assert result == "最终答案"
        text = captured["text"]
        assert "【证据 1】" in text
        assert "计算机学院 - 人工智能（a.pdf）" in text
        assert "人工智能学分要求" in text
        assert "user：你好" in text
        # 内容过短的碎片不作为证据进入提示词。
        assert "太短" not in text

    def test_non_runnable_llm_fails_at_invoke(self):
        chain = pipeline.get_rag_chain({"documents": []}, llm=SimpleNamespace())

        with pytest.raises(ValueError, match="Runnable"):
            chain.invoke({"query": "q", "history": []})

    async def test_astream_yields_single_result(self):
        chain = pipeline.get_rag_chain(
            {"documents": []}, llm=RunnableLambda(lambda prompt_value: "流式答案")
        )

        chunks = [chunk async for chunk in chain.astream({"query": "q", "history": []})]

        assert chunks == ["流式答案"]
