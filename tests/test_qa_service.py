"""app/services/qa_service.py 问答服务确定性单测。

通过 monkeypatch 替换 qa_service 模块级引用的 AgentCoordinator/AgentRouter。
"""

import asyncio
import types

import pytest

from app.core.config import ConfigFactory
from app.services import qa_service
from app.services.qa_service import QAService


def _plan(use_agents: bool, orchestration: str = "sequential"):
    """执行计划桩，字段与 AgentRouter.get_execution_plan 一致。"""

    return {
        "use_agents": use_agents,
        "mode": "auto",
        "orchestration": orchestration,
        "complexity": 0.8 if use_agents else 0.0,
        "enabled_agents": ["qa", "reviewer"],
    }


@pytest.fixture
def stub_agents(monkeypatch):
    """替换 qa_service 模块内的智能体引用，并返回桩对象便于按用例覆写。"""

    async def process_orchestrated(query, context):
        return {"mode": "orchestrate", "query": query, "context": context}

    coordinator = types.SimpleNamespace(
        process_with_routing=staticmethod(
            lambda query, context: {
                "mode": "simple",
                "query": query,
                "context": context,
            }
        ),
        process_simple=staticmethod(
            lambda query, context: {"mode": "simple", "query": query, "context": context}
        ),
        process_complex=staticmethod(
            lambda query, context: {"mode": "multi_agent", "query": query, "context": context}
        ),
        process_orchestrated=process_orchestrated,
        get_agents_info=staticmethod(lambda: [{"name": "qa"}, {"name": "doc"}]),
    )
    router = types.SimpleNamespace(
        ORCHESTRATION_DAG="dag",
        get_routing_info=lambda query: {"route": "rag", "query": query},
        get_execution_plan=lambda query: _plan(False),
    )
    monkeypatch.setattr(qa_service, "AgentCoordinator", coordinator)
    monkeypatch.setattr(qa_service, "AgentRouter", router)
    return types.SimpleNamespace(coordinator=coordinator, router=router)


def _run_async(query, **kwargs):
    return asyncio.run(QAService.answer_question_async(query, **kwargs))


@pytest.fixture
def reset_config(monkeypatch):
    """重置 ConfigFactory 单例状态。"""
    monkeypatch.setattr(ConfigFactory, "_instance", None)
    monkeypatch.setattr(ConfigFactory, "_config", {})
    yield
    monkeypatch.setattr(ConfigFactory, "_instance", None)
    monkeypatch.setattr(ConfigFactory, "_config", {})


class TestAnswerQuestion:
    def test_returns_result(self, stub_agents):
        result = QAService.answer_question(
            "毕业学分要求",
            conversation_id=1,
            retrieval_context="ctx",
            sources=[{"id": 1}],
            options={"k": 3},
        )
        assert result["mode"] == "simple"
        assert result["query"] == "毕业学分要求"
        assert result["context"]["conversation_id"] == 1
        assert result["context"]["retrieval_context"] == "ctx"
        assert result["context"]["sources"] == [{"id": 1}]
        assert result["context"]["options"] == {"k": 3}

    def test_defaults(self, stub_agents):
        result = QAService.answer_question("你好")
        assert result["context"]["sources"] == []
        assert result["context"]["options"] == {}

    def test_exception_wrapped(self, monkeypatch, stub_agents):
        class _FailCoordinator:
            @staticmethod
            def process_with_routing(query, context):
                raise ValueError("boom")

        monkeypatch.setattr(qa_service, "AgentCoordinator", _FailCoordinator)
        with pytest.raises(Exception) as exc_info:
            QAService.answer_question("问题")
        assert isinstance(exc_info.value, Exception)


class TestAnswerQuestionAsync:
    """answer_question_async 的三条分支：纯 RAG / 顺序协作 / DAG 编排。"""

    def test_simple_branch_when_agents_disabled(self, stub_agents):
        result = _run_async(
            "你好",
            conversation_id=1,
            retrieval_context="ctx",
            sources=[{"id": 1}],
            history=[{"role": "user", "content": "上文"}],
        )

        assert result["mode"] == "simple"
        assert result["execution_plan"]["use_agents"] is False
        assert result["context"]["history"] == [{"role": "user", "content": "上文"}]
        assert result["context"]["retrieval_context"] == "ctx"

    def test_sequential_branch_when_agents_enabled(self, stub_agents):
        stub_agents.router.get_execution_plan = lambda query: _plan(True, "sequential")

        result = _run_async("对比两个专业")

        assert result["mode"] == "multi_agent"
        assert result["execution_plan"]["orchestration"] == "sequential"

    def test_dag_branch_uses_orchestrated_flow(self, stub_agents):
        stub_agents.router.get_execution_plan = lambda query: _plan(True, "dag")

        result = _run_async("对比两个专业", retrieval_context="证据")

        assert result["mode"] == "orchestrate"
        assert result["execution_plan"]["orchestration"] == "dag"
        assert result["context"]["retrieval_context"] == "证据"

    def test_defaults_sources_and_options(self, stub_agents):
        result = _run_async("你好")

        assert result["context"]["sources"] == []
        assert result["context"]["options"] == {}
        assert result["context"]["history"] == []

    def test_exception_is_reraised(self, stub_agents, monkeypatch):
        def boom(query, context):
            raise RuntimeError("智能体不可用")

        monkeypatch.setattr(stub_agents.coordinator, "process_simple", boom)

        with pytest.raises(RuntimeError, match="智能体不可用"):
            _run_async("问题")


class TestRoutingInfo:
    def test_get_routing_info(self, stub_agents):
        assert QAService.get_routing_info("对比专业") == {
            "route": "rag",
            "query": "对比专业",
        }

    def test_get_agents_info(self, stub_agents):
        assert QAService.get_agents_info() == [{"name": "qa"}, {"name": "doc"}]


class TestUpdateRoutingConfig:
    def test_update_all_fields(self, stub_agents, reset_config):
        result = QAService.update_routing_config(
            enabled=True, mode="always", threshold=0.8, agents=["qa"]
        )
        assert result["enabled"] is True
        assert result["mode"] == "always"
        assert result["complexity_threshold"] == 0.8
        assert result["enabled_agents"] == ["qa"]

    def test_update_partial(self, stub_agents, reset_config):
        result = QAService.update_routing_config(enabled=False)
        assert result["enabled"] is False

    def test_no_updates_returns_empty_section(self, stub_agents, reset_config):
        result = QAService.update_routing_config()
        assert result == {}
