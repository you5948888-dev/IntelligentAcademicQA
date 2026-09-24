"""app/services/qa_service.py 问答服务确定性单测。

通过 monkeypatch 替换 qa_service 模块级引用的 AgentCoordinator/AgentRouter。
"""

import types

import pytest

from app.core.config import ConfigFactory
from app.services import qa_service
from app.services.qa_service import QAService


@pytest.fixture
def stub_agents(monkeypatch):
    """替换 qa_service 模块内的智能体引用。"""
    coordinator = types.SimpleNamespace(
        process_with_routing=staticmethod(
            lambda query, context: {
                "mode": "simple",
                "query": query,
                "context": context,
            }
        ),
        get_agents_info=staticmethod(lambda: [{"name": "qa"}, {"name": "doc"}]),
    )
    router = types.SimpleNamespace(
        get_routing_info=staticmethod(lambda query: {"route": "rag", "query": query})
    )
    monkeypatch.setattr(qa_service, "AgentCoordinator", coordinator)
    monkeypatch.setattr(qa_service, "AgentRouter", router)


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
