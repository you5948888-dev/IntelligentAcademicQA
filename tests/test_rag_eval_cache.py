"""rag.eval_cache.invoke_rag 主问答链路确定性单测。

重点验证「多智能体开关」在主请求链路上真实生效：
- use_agents=False 走纯 RAG 生成链，use_agents=True 走多智能体
- 两条路径产出的隐藏协议（DEBUG/SOURCES_JSON/SOURCES 文本）完全一致
- 多轮对话记忆、审计日志接入主链路
所有外部依赖（检索/生成链/智能体/记忆/审计）均以桩注入，不触达真实 LLM 与向量库。
"""

import asyncio
import json
from types import SimpleNamespace

import pytest

import rag.eval_cache as rag_eval_cache
from app.agents.router import AgentRouter
from app.memory.conversation_memory import ConversationMemory
from app.services.qa_service import QAService


class _FakeChain:
    """流式生成链桩：记录入参并逐片产出。"""

    def __init__(self, chunks=("模型", "回答")):
        self.chunks = chunks
        self.calls = []

    async def astream(self, input_data):
        # history 是主链路持有的可变列表，这里取快照，避免被后续写入污染断言。
        self.calls.append({"query": input_data["query"], "history": list(input_data["history"])})
        for chunk in self.chunks:
            yield chunk


def _retrieve_result():
    """检索结果桩：故意不放 documents，聚焦生成阶段的分流行为。"""

    return {
        "documents": [],
        "sources": [
            {
                "college": "全校通用",
                "major": "计算机",
                "source_file": "手册.pdf",
                "page": "3",
                "snippet": "证据片段",
            }
        ],
        "debug": {"original_query": "问题"},
    }


def _plan(use_agents: bool, orchestration: str = "sequential"):
    return {
        "use_agents": use_agents,
        "mode": "auto",
        "orchestration": orchestration,
        "complexity": 0.8 if use_agents else 0.0,
        "enabled_agents": ["qa", "reviewer"],
    }


@pytest.fixture
def env(monkeypatch):
    """统一桩环境：检索/生成链/记忆/审计全部可观测。"""
    memory = ConversationMemory()
    chain = _FakeChain()
    namespace = SimpleNamespace(
        memory=memory,
        chain=chain,
        retrieved=[],
        audits=[],
        agents=[],
        plan=_plan(False),
    )

    def retrieve(input_data, llm=None, options=None):
        namespace.retrieved.append(
            {"query": input_data["query"], "history": list(input_data["history"])}
        )
        return _retrieve_result()

    async def agent_answer(
        query, conversation_id=None, retrieval_context="", sources=None, options=None, history=None
    ):
        namespace.agents.append(
            {
                "query": query,
                "conversation_id": conversation_id,
                "retrieval_context": retrieval_context,
                "sources": sources,
                "history": list(history or []),
            }
        )
        return {"mode": "multi_agent", "answer": "智能体回答"}

    monkeypatch.setattr(rag_eval_cache, "retrieve_documents", retrieve)
    monkeypatch.setattr(rag_eval_cache, "get_rag_chain", lambda *a, **k: chain)
    monkeypatch.setattr(
        rag_eval_cache,
        "_audit_query",
        lambda conversation_id, mode, source_count: namespace.audits.append(
            {"conversation_id": conversation_id, "mode": mode, "source_count": source_count}
        ),
    )
    monkeypatch.setattr(
        AgentRouter, "get_execution_plan", staticmethod(lambda query: dict(namespace.plan))
    )
    monkeypatch.setattr(QAService, "answer_question_async", staticmethod(agent_answer))
    monkeypatch.setattr("app.memory.conversation_memory.conversation_memory", memory)
    return namespace


def _run(**kwargs):
    """跑完一次 invoke_rag，返回全部 chunk。"""

    async def collect():
        chunks = []
        async for chunk in rag_eval_cache.invoke_rag(**kwargs):
            chunks.append(chunk)
        return chunks

    return asyncio.run(collect())


def _parse(chunks):
    """按隐藏协议拆出 正文 / debug / sources / 文本来源。"""
    text = "".join(chunks)
    body, _, rest = text.partition(rag_eval_cache.DEBUG_START)
    debug_json, _, rest = rest.partition(rag_eval_cache.DEBUG_END)
    _, _, rest = rest.partition(rag_eval_cache.SOURCES_JSON_START)
    sources_json, _, rest = rest.partition(rag_eval_cache.SOURCES_JSON_END)
    _, _, rest = rest.partition(rag_eval_cache.SOURCES_START)
    footer, _, _ = rest.partition(rag_eval_cache.SOURCES_END)
    return body, json.loads(debug_json), json.loads(sources_json), footer


class TestSwitchOff:
    """多智能体关闭时，主链路必须回到纯 RAG，且不触碰任何智能体。"""

    def test_uses_rag_chain(self, env):
        body, debug, sources, footer = _parse(_run(query="学分要求", conversation_id=1, history=[]))

        assert body == "模型回答"
        assert env.chain.calls == [{"query": "学分要求", "history": []}]
        assert env.agents == []
        assert sources[0]["source_file"] == "手册.pdf"
        assert footer.startswith("[1] 全校通用-计算机 | 手册.pdf | 第3页")
        assert debug["agent_plan"]["use_agents"] is False

    def test_protocol_markers_are_ordered(self, env):
        text = "".join(_run(query="学分要求", conversation_id=1, history=[]))
        positions = [
            text.index(rag_eval_cache.DEBUG_START),
            text.index(rag_eval_cache.DEBUG_END),
            text.index(rag_eval_cache.SOURCES_JSON_START),
            text.index(rag_eval_cache.SOURCES_JSON_END),
            text.index(rag_eval_cache.SOURCES_START),
            text.index(rag_eval_cache.SOURCES_END),
        ]
        assert positions == sorted(positions)


class TestSwitchOn:
    """多智能体打开时，主链路改由智能体产出答案，协议保持不变。"""

    def test_uses_agent_answer(self, env):
        env.plan = _plan(True)
        body, debug, sources, footer = _parse(
            _run(query="对比两个专业", conversation_id=7, history=[])
        )

        assert body == "智能体回答"
        assert env.chain.calls == []
        assert env.agents[0]["query"] == "对比两个专业"
        assert env.agents[0]["conversation_id"] == 7
        assert sources  # 溯源信息仍来自主链路的检索结果
        assert footer
        assert debug["agent_plan"] == _plan(True)
        assert env.audits == [{"conversation_id": 7, "mode": "multi_agent", "source_count": 1}]

    def test_agent_answer_is_streamed_in_chunks(self, env):
        env.plan = _plan(True)
        chunks = _run(query="对比两个专业", conversation_id=1, history=[])
        # 分片输出：第一片只是答案的前缀，保证前端仍有打字机效果。
        assert chunks[0] == "智能体回答"[: rag_eval_cache.STREAM_CHUNK_SIZE]
        assert "".join(chunks).startswith("智能体回答")

    def test_agent_failure_falls_back_to_rag(self, env, monkeypatch):
        env.plan = _plan(True)

        async def boom(*args, **kwargs):
            raise RuntimeError("智能体不可用")

        monkeypatch.setattr(QAService, "answer_question_async", staticmethod(boom))

        body, _, _, _ = _parse(_run(query="对比两个专业", conversation_id=1, history=[]))

        assert body == "模型回答"
        assert env.chain.calls  # 已回退到 RAG 生成链
        assert env.audits[0]["mode"] == "rag_fallback"

    def test_dag_orchestration_mode_is_reported(self, env):
        env.plan = _plan(True, orchestration="dag")
        _run(query="对比两个专业", conversation_id=1, history=[])

        assert env.audits[0]["mode"] == "multi_agent"
        assert env.plan["orchestration"] == "dag"


class TestConversationMemoryOnMainPath:
    """多轮对话记忆在主链路上的读写。"""

    def test_loads_history_from_memory_when_caller_has_none(self, env):
        env.memory.record_turn(9, "上一轮问题", "上一轮回答")

        _run(query="它呢", conversation_id=9, history=[])

        assert env.retrieved[0]["history"] == [
            {"role": "user", "content": "上一轮问题"},
            {"role": "ai", "content": "上一轮回答"},
        ]

    def test_explicit_history_wins_over_memory(self, env):
        env.memory.record_turn(9, "记忆里的问题", "记忆里的回答")

        _run(query="追问", conversation_id=9, history=[{"role": "user", "content": "外部历史"}])

        assert env.retrieved[0]["history"] == [{"role": "user", "content": "外部历史"}]

    def test_records_turn_into_memory(self, env):
        _run(query="新问题", conversation_id=9, history=[])

        assert env.memory.get_history(9) == [
            {"role": "user", "content": "新问题"},
            {"role": "ai", "content": "模型回答"},
        ]

    def test_memory_failure_does_not_break_answer(self, env, monkeypatch):
        def boom(*args, **kwargs):
            raise RuntimeError("记忆写入失败")

        monkeypatch.setattr(ConversationMemory, "record_turn", boom)

        body, _, _, _ = _parse(_run(query="问题", conversation_id=1, history=[]))
        assert body == "模型回答"


class TestHelpers:
    def test_stream_text_splits_by_chunk_size(self):
        assert list(rag_eval_cache._stream_text("abcdef", chunk_size=4)) == ["abcd", "ef"]
        assert list(rag_eval_cache._stream_text("", chunk_size=4)) == []

    def test_audit_helper_records_metadata_only(self, monkeypatch):
        from app.enterprise import audit as audit_module

        records = []
        monkeypatch.setattr(audit_module, "log_audit", lambda **kwargs: records.append(kwargs))

        rag_eval_cache._audit_query(5, "multi_agent", 3)

        assert records == [
            {
                "action": audit_module.AuditAction.QUERY_SUBMIT,
                "details": {"conversation_id": 5, "mode": "multi_agent", "source_count": 3},
            }
        ]

    def test_audit_helper_swallows_failure(self, monkeypatch):
        from app.enterprise import audit as audit_module

        def boom(**kwargs):
            raise RuntimeError("审计不可用")

        monkeypatch.setattr(audit_module, "log_audit", boom)

        # 审计失败不得向上抛出，否则会截断已经开始的流式响应。
        rag_eval_cache._audit_query(1, "rag", 0)
