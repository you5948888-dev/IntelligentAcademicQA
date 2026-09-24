"""智能体实现与任务编排的确定性单测。

覆盖：
- base_agent 四个智能体的真实行为（LLM 用桩替换，其余走可复现的规则/降级路径）
- collaboration 的依赖图分层并行编排（拓扑排序、依赖隔离、失败传播、汇聚聚合）
"""

import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import app.agents.base_agent as base_agent
import app.services.recommendation_service as recommendation_service
from app.agents import (
    AgentCoordinator,
    AgentRole,
    DocAnalyzerAgent,
    QAAgent,
    RecommenderAgent,
    ReviewerAgent,
    SubTask,
    TaskOrchestrator,
    TaskPlan,
    TaskPlanner,
    orchestrate_agents,
)
from app.agents.collaboration import ParallelExecutor, TaskStatus


class _FakeLLM:
    """LLM 桩：固定返回或抛出。"""

    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error

    def invoke(self, prompt):
        if self.error is not None:
            raise self.error
        return self.response


# ---------------------------------------------------------------------------
# QAAgent
# ---------------------------------------------------------------------------


class TestQAAgent:
    def test_missing_query_returns_error(self):
        result = QAAgent().process({})
        assert result["status"] == "error"
        assert "query" in result["error"]

    def test_answer_from_llm(self, monkeypatch):
        monkeypatch.setattr(base_agent.LLMFactory, "get_llm", lambda: _FakeLLM("  160 学分  "))
        result = QAAgent().process({"query": "学分要求", "sources": [{"page": 1}]})
        assert result["status"] == "success"
        assert result["answer"] == "160 学分"
        assert result["sources"] == [{"page": 1}]

    def test_falls_back_to_context_when_llm_fails(self, monkeypatch):
        monkeypatch.setattr(
            base_agent.LLMFactory, "get_llm", lambda: _FakeLLM(error=RuntimeError("down"))
        )
        result = QAAgent().process({"query": "学分要求", "retrieval_context": "最低160学分。"})
        assert result["status"] == "success"
        assert result["answer"].startswith("根据检索到的资料：")
        assert "最低160学分" in result["answer"]

    def test_falls_back_when_llm_returns_blank(self, monkeypatch):
        monkeypatch.setattr(base_agent.LLMFactory, "get_llm", lambda: _FakeLLM("   "))
        result = QAAgent().process({"query": "学分要求", "retrieval_context": "最低160学分。"})
        assert result["answer"].startswith("根据检索到的资料：")

    def test_reports_no_material_without_context(self, monkeypatch):
        monkeypatch.setattr(
            base_agent.LLMFactory, "get_llm", lambda: _FakeLLM(error=RuntimeError("down"))
        )
        result = QAAgent().process({"query": "学分要求"})
        assert result["status"] == "success"
        assert "未检索到" in result["answer"]
        assert result["sources"] == []


# ---------------------------------------------------------------------------
# DocAnalyzerAgent
# ---------------------------------------------------------------------------


class TestDocAnalyzerAgent:
    def test_missing_document_returns_error(self):
        assert DocAnalyzerAgent().process({"document": "  "})["status"] == "error"

    def test_extracts_summary_and_keywords(self):
        document = "人工智能专业课程。人工智能专业学分要求为160学分。"
        result = DocAnalyzerAgent().process({"document": document})
        analysis = result["analysis"]

        assert result["status"] == "success"
        assert analysis["summary"] == "人工智能专业课程"
        assert len(analysis["keywords"]) == 5
        assert {"人工", "智能", "专业"} <= set(analysis["keywords"])
        assert analysis["topics"] == analysis["keywords"][:3]

    def test_keywords_ranked_by_frequency(self):
        # "人工智能" 出现两次，其二元组应排在只出现一次的词之前。
        keywords = DocAnalyzerAgent._extract_keywords("人工智能专业，人工智能课程。")
        assert keywords[0] == "人工"

    def test_single_han_run_is_a_keyword(self):
        assert DocAnalyzerAgent._extract_keywords("好") == ["好"]

    def test_summary_falls_back_when_no_sentence_content(self):
        assert DocAnalyzerAgent._summarize("。。。") == "。。。"
        assert DocAnalyzerAgent._summarize("  ") == ""


# ---------------------------------------------------------------------------
# 智能体基类契约与异常兜底
# ---------------------------------------------------------------------------


_AGENTS = [QAAgent, DocAnalyzerAgent, RecommenderAgent, ReviewerAgent]


class TestAgentContract:
    def test_get_info_reports_name_and_role(self):
        for agent_cls in _AGENTS:
            agent = agent_cls()
            assert agent.get_info() == {"name": agent.name, "role": agent.role.value}

    def test_roles_are_unique_and_registered(self):
        roles = [agent_cls().role for agent_cls in _AGENTS]
        assert len(set(roles)) == len(roles)
        assert set(roles) == set(AgentRole)

    def test_malformed_input_returns_error_instead_of_raising(self):
        # 非字典入参会在取参时抛 AttributeError，必须被兜底成 error 结构。
        for agent_cls in _AGENTS:
            result = agent_cls().process(None)
            assert result["status"] == "error"
            assert result["agent"] == agent_cls().name
            assert result["error"]


# ---------------------------------------------------------------------------
# RecommenderAgent
# ---------------------------------------------------------------------------


class TestRecommenderAgent:
    def test_uses_conversation_context(self, monkeypatch):
        captured = {}

        def fake_get_recommendations(conversation_id=None, limit=3):
            captured["conversation_id"] = conversation_id
            captured["limit"] = limit
            return ["问题A", "问题B"]

        monkeypatch.setattr(
            recommendation_service.RecommendationService,
            "get_recommendations",
            staticmethod(fake_get_recommendations),
        )

        result = RecommenderAgent().process({"context": {"conversation_id": 42}})

        assert result["status"] == "success"
        assert result["recommendations"] == ["问题A", "问题B"]
        assert captured == {"conversation_id": 42, "limit": 3}

    def test_tolerates_non_dict_context(self, monkeypatch):
        monkeypatch.setattr(
            recommendation_service.RecommendationService,
            "get_recommendations",
            staticmethod(lambda conversation_id=None, limit=3: []),
        )
        result = RecommenderAgent().process({"context": "纯文本上下文"})
        assert result["status"] == "success"
        assert result["recommendations"] == []


# ---------------------------------------------------------------------------
# ReviewerAgent
# ---------------------------------------------------------------------------


class TestReviewerAgent:
    def test_valid_answer_passes_review(self, monkeypatch):
        monkeypatch.setattr(base_agent.LLMFactory, "get_llm", lambda: _FakeLLM("不是JSON"))

        agent = ReviewerAgent()
        result = agent.process(
            {
                "query": "学分要求",
                "answer": "人工智能专业最低毕业学分要求为160学分，包含必修课120学分和选修课40学分。",
                "context": "人工智能专业最低毕业学分要求为160学分。",
            }
        )

        review = result["review"]
        assert review["is_valid"] is True
        assert review["confidence"] == 1.0
        assert review["suggestions"] == []
        assert review["quality_level"] == "excellent"

    def test_poor_answer_fails_review(self, monkeypatch):
        monkeypatch.setattr(base_agent.LLMFactory, "get_llm", lambda: _FakeLLM(""))

        result = ReviewerAgent().process({"query": "学分要求", "answer": "不知道"})

        review = result["review"]
        assert review["is_valid"] is False
        # 规则扣分：过短30 + 否定词20 + 不相关20 + 缺数据15 = 85 → 15 分。
        assert review["confidence"] == 0.15
        assert review["suggestions"]
        assert review["quality_level"] == "poor"

    def test_evaluator_is_reused(self):
        agent = ReviewerAgent()
        assert agent._get_evaluator() is agent._get_evaluator()


# ---------------------------------------------------------------------------
# TaskPlanner
# ---------------------------------------------------------------------------


class TestTaskPlanner:
    def test_comparison_plan_uses_linear_pipeline(self):
        plan = TaskPlanner().plan("对比人工智能和计算机专业的区别")

        assert plan.id.startswith("plan_")
        assert plan.description == "对比人工智能和计算机专业的区别"
        assert [t.name for t in plan.subtasks] == ["检索信息", "分析对比", "生成答案"]
        assert [t.agent_type for t in plan.subtasks] == ["qa", "doc_analyzer", "qa"]

        ids = [t.id for t in plan.subtasks]
        assert plan.dependencies == {ids[1]: [ids[0]], ids[2]: [ids[1]]}
        assert len(set(ids)) == 3  # 子任务 ID 唯一

    @pytest.mark.parametrize(
        ("description", "types"),
        [
            ("总结培养方案要点", ["qa", "doc_analyzer"]),
            ("推荐几门课程", ["qa", "recommender"]),
            ("分析就业前景", ["qa", "doc_analyzer"]),
            ("学分要求是多少", ["qa"]),
        ],
    )
    def test_plan_types(self, description, types):
        plan = TaskPlanner().plan(description)
        assert [t.agent_type for t in plan.subtasks] == types

    def test_all_agent_types_are_valid_roles(self):
        valid = {role.value for role in AgentRole}
        for description in ["对比A和B", "总结方案", "推荐课程", "分析前景", "普通提问"]:
            plan = TaskPlanner().plan(description)
            assert {t.agent_type for t in plan.subtasks} <= valid

    def test_single_task_has_no_dependencies(self):
        plan = TaskPlanner().plan("普通提问")
        assert plan.dependencies == {}


# ---------------------------------------------------------------------------
# ParallelExecutor 拓扑排序
# ---------------------------------------------------------------------------


def _task(task_id):
    return SubTask(id=task_id, name=task_id, agent_type="qa", input_data={})


def _plan(subtasks, dependencies=None):
    return TaskPlan(
        id="plan_test",
        description="test",
        subtasks=subtasks,
        dependencies=dependencies or {},
    )


class TestTopologicalSort:
    def test_linear_chain(self):
        batches = ParallelExecutor()._topological_sort(
            _plan([_task("a"), _task("b"), _task("c")], {"b": ["a"], "c": ["b"]})
        )
        assert batches == [["a"], ["b"], ["c"]]

    def test_diamond_groups_parallel_batch(self):
        batches = ParallelExecutor()._topological_sort(
            _plan(
                [_task("a"), _task("b"), _task("c"), _task("d")],
                {"b": ["a"], "c": ["a"], "d": ["b", "c"]},
            )
        )
        assert batches == [["a"], ["b", "c"], ["d"]]

    def test_independent_tasks_share_single_batch(self):
        batches = ParallelExecutor()._topological_sort(_plan([_task("a"), _task("b")]))
        assert batches == [["a", "b"]]

    def test_cycle_raises(self):
        with pytest.raises(ValueError, match="环"):
            ParallelExecutor()._topological_sort(
                _plan([_task("a"), _task("b")], {"a": ["b"], "b": ["a"]})
            )

    def test_dangling_dependency_is_ignored(self):
        batches = ParallelExecutor()._topological_sort(_plan([_task("a")], {"a": ["ghost"]}))
        assert batches == [["a"]]


# ---------------------------------------------------------------------------
# ParallelExecutor 执行
# ---------------------------------------------------------------------------


class _RecordingAgent:
    """同步桩智能体：记录入参并按名字返回结果。"""

    def __init__(self, name, fail=False):
        self.name = name
        self.fail = fail
        self.payloads = []

    def process(self, input_data):
        self.payloads.append(input_data)
        if self.fail:
            raise RuntimeError(f"{self.name} 失败")
        return {"status": "success", "agent": self.name}


class TestExecutorRun:
    def test_injects_only_declared_dependencies(self):
        executor = ParallelExecutor()
        plan = _plan([_task("a"), _task("b")], {"b": ["a"]})
        agents = {"qa": _RecordingAgent("qa")}

        result = asyncio.run(executor.execute(plan, lambda _t: agents["qa"]))

        first, second = agents["qa"].payloads
        assert first["dependency_results"] == {}
        assert second["dependency_results"] == {"a": {"status": "success", "agent": "qa"}}
        assert result["final_task"] == "b"
        assert result["final_result"] == {"status": "success", "agent": "qa"}
        assert set(result["all_results"]) == {"a", "b"}

    def test_task_input_data_is_not_mutated(self):
        executor = ParallelExecutor()
        task = _task("a")
        asyncio.run(executor.execute(_plan([task]), lambda _t: _RecordingAgent("qa")))
        assert task.input_data == {}

    def test_marks_completed_tasks(self):
        executor = ParallelExecutor()
        plan = _plan([_task("a"), _task("b")], {"b": ["a"]})
        asyncio.run(executor.execute(plan, lambda _t: _RecordingAgent("qa")))
        assert [t.status for t in plan.subtasks] == [TaskStatus.COMPLETED, TaskStatus.COMPLETED]

    def test_supports_async_agents(self):
        class _AsyncAgent:
            def __init__(self):
                self.calls = 0

            async def process(self, input_data):
                self.calls += 1
                return {"status": "success", "agent": "async"}

        agent = _AsyncAgent()
        result = asyncio.run(ParallelExecutor().execute(_plan([_task("a")]), lambda _t: agent))

        assert agent.calls == 1
        assert result["final_result"] == {"status": "success", "agent": "async"}

    def test_records_failure_and_skips_downstream(self):
        executor = ParallelExecutor()
        plan = _plan([_task("a"), _task("b")], {"b": ["a"]})
        calls = []

        def factory(agent_type):
            calls.append(agent_type)
            return _RecordingAgent("boom", fail=True)

        result = asyncio.run(executor.execute(plan, factory))

        assert result["all_results"]["a"]["status"] == "error"
        assert "boom 失败" in result["all_results"]["a"]["error"]
        # 依赖失败 → 下游任务标记失败且不再调用智能体。
        assert result["all_results"]["b"] == {"status": "error", "error": "依赖任务失败: a"}
        assert len(calls) == 1
        assert [t.status for t in plan.subtasks] == [TaskStatus.FAILED, TaskStatus.FAILED]

    def test_empty_plan_yields_no_final_result(self):
        result = asyncio.run(ParallelExecutor().execute(_plan([]), lambda _t: None))
        assert result["final_task"] is None
        assert result["final_result"] is None
        assert result["all_results"] == {}


# ---------------------------------------------------------------------------
# TaskOrchestrator
# ---------------------------------------------------------------------------


class TestTaskOrchestrator:
    def test_orchestrate_runs_full_pipeline(self):
        seen = []

        def factory(agent_type):
            return _RecordingAgent(agent_type)

        original_init = _RecordingAgent.__init__

        def spy_init(self, name, fail=False):
            original_init(self, name, fail)
            seen.append(name)

        _RecordingAgent.__init__ = spy_init
        try:
            result = asyncio.run(
                TaskOrchestrator().orchestrate("对比人工智能和计算机专业", factory)
            )
        finally:
            _RecordingAgent.__init__ = original_init

        assert seen == ["qa", "doc_analyzer", "qa"]
        assert result["final_result"] == {"status": "success", "agent": "qa"}
        assert len(result["all_results"]) == 3

    def test_convenience_function(self):
        result = asyncio.run(
            orchestrate_agents("推荐课程", lambda agent_type: _RecordingAgent(agent_type))
        )
        assert result["description"] == "推荐课程"
        assert result["final_task"] is not None

    def test_aggregate_exposes_subtask_metadata(self):
        result = asyncio.run(
            orchestrate_agents("对比人工智能和计算机专业", lambda t: _RecordingAgent(t))
        )
        assert [task["name"] for task in result["subtasks"]] == ["检索信息", "分析对比", "生成答案"]
        assert [task["agent_type"] for task in result["subtasks"]] == ["qa", "doc_analyzer", "qa"]
        assert all(task["status"] == TaskStatus.COMPLETED.value for task in result["subtasks"])


# ---------------------------------------------------------------------------
# 编排上下文种子注入
# ---------------------------------------------------------------------------


class TestPlanContextSeed:
    def test_context_is_seeded_into_every_subtask(self):
        plan = TaskPlanner().plan(
            "对比人工智能和计算机专业",
            {"retrieval_context": "证据", "conversation_id": 7},
        )
        for task in plan.subtasks:
            assert task.input_data["retrieval_context"] == "证据"
            assert task.input_data["conversation_id"] == 7

    def test_task_keys_win_over_context(self):
        plan = TaskPlanner().plan("对比A和B", {"query": "被覆盖", "stage": "generate"})
        assert plan.subtasks[0].input_data["query"] == "对比A和B"
        assert plan.subtasks[0].input_data["stage"] == "retrieve"

    def test_orchestrate_passes_context_down(self):
        agents = []

        def factory(agent_type):
            agent = _RecordingAgent(agent_type)
            agents.append(agent)
            return agent

        asyncio.run(
            orchestrate_agents("总结培养方案", factory, context={"retrieval_context": "证据"})
        )

        assert len(agents) == 2
        assert all(agent.payloads[0]["retrieval_context"] == "证据" for agent in agents)


# ---------------------------------------------------------------------------
# QAAgent 的编排阶段行为
# ---------------------------------------------------------------------------


class _PromptRecordingLLM:
    """记录提示词的 LLM 桩，用于断言上下文是否真的被喂进提示词。"""

    def __init__(self, response: str = "生成答案"):
        self.response = response
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return self.response


class TestQAAgentStages:
    def test_retrieve_stage_short_circuits_without_llm(self, monkeypatch):
        def boom():
            raise AssertionError("检索节点不应调用 LLM")

        monkeypatch.setattr(base_agent.LLMFactory, "get_llm", boom)

        result = QAAgent().process(
            {
                "query": "学分要求",
                "stage": "retrieve",
                "retrieval_context": "证据",
                "sources": [{"page": 1}],
            }
        )

        assert result["status"] == "success"
        assert result["retrieved_context"] == "证据"
        assert result["sources"] == [{"page": 1}]
        assert "answer" not in result

    def test_generate_stage_uses_upstream_text_when_context_missing(self, monkeypatch):
        llm = _PromptRecordingLLM()
        monkeypatch.setattr(base_agent.LLMFactory, "get_llm", lambda: llm)

        result = QAAgent().process(
            {
                "query": "学分要求",
                "stage": "generate",
                "dependency_results": {
                    "t1": {"status": "success", "retrieved_context": "上游证据"}
                },
            }
        )

        assert result["answer"] == "生成答案"
        assert "上游证据" in llm.prompts[0]

    def test_direct_context_takes_priority_over_upstream(self, monkeypatch):
        llm = _PromptRecordingLLM()
        monkeypatch.setattr(base_agent.LLMFactory, "get_llm", lambda: llm)

        QAAgent().process(
            {
                "query": "学分要求",
                "retrieval_context": "直连证据",
                "dependency_results": {"t1": {"retrieved_context": "上游证据"}},
            }
        )

        assert "直连证据" in llm.prompts[0]
        assert "上游证据" not in llm.prompts[0]


class TestUpstreamTextExtraction:
    def test_prefers_answer_then_context_then_summary(self):
        text = base_agent._extract_upstream_text(
            {
                "t1": {"answer": "答案"},
                "t2": {"retrieved_context": "证据"},
                "t3": {"analysis": {"summary": "摘要"}},
            }
        )
        assert text == "答案\n\n证据\n\n摘要"

    @pytest.mark.parametrize("value", [None, "纯文本", 42, [1, 2]])
    def test_tolerates_non_dict_input(self, value):
        assert base_agent._extract_upstream_text(value) == ""

    def test_skips_unknown_result_shapes(self):
        assert base_agent._extract_upstream_text({"t1": {"status": "success"}}) == ""


class TestDocAnalyzerFallbacks:
    def test_uses_retrieval_context_when_document_missing(self):
        result = DocAnalyzerAgent().process({"retrieval_context": "人工智能专业学分要求。"})
        assert result["status"] == "success"
        assert result["analysis"]["summary"] == "人工智能专业学分要求"

    def test_uses_upstream_retrieved_context(self):
        result = DocAnalyzerAgent().process(
            {"dependency_results": {"t1": {"retrieved_context": "软件工程专业课程。"}}}
        )
        assert result["status"] == "success"
        assert "软件工程" in result["analysis"]["summary"]

    def test_uses_upstream_answer(self):
        result = DocAnalyzerAgent().process(
            {"dependency_results": {"t1": {"answer": "上游答案。"}}}
        )
        assert result["status"] == "success"
        assert result["analysis"]["summary"] == "上游答案"

    def test_uses_upstream_analysis_summary(self):
        result = DocAnalyzerAgent().process(
            {"dependency_results": {"t1": {"analysis": {"summary": "上游摘要"}}}}
        )
        assert result["status"] == "success"
        assert result["analysis"]["summary"] == "上游摘要"

    def test_still_errors_without_any_text(self):
        assert DocAnalyzerAgent().process({"statistics": {}})["status"] == "error"


# ---------------------------------------------------------------------------
# AgentCoordinator 编排模式
# ---------------------------------------------------------------------------


class _StubRoleAgent:
    """按角色返回不同结果结构的桩智能体。"""

    def __init__(self, role, calls):
        self.role = role
        self.calls = calls

    def process(self, input_data):
        self.calls.append((self.role, dict(input_data)))
        if self.role == AgentRole.QA.value:
            if input_data.get("stage") == "retrieve":
                return {
                    "status": "success",
                    "agent": self.role,
                    "retrieved_context": input_data.get("retrieval_context", ""),
                    "sources": [],
                }
            return {"status": "success", "agent": self.role, "answer": "编排生成答案"}
        if self.role == AgentRole.DOC_ANALYZER.value:
            return {
                "status": "success",
                "agent": self.role,
                "analysis": {"summary": "摘要", "keywords": [], "topics": []},
            }
        return {"status": "success", "agent": self.role}


@pytest.fixture
def stub_coordinator(monkeypatch):
    """把协调器的智能体来源换成桩，避免依赖真实 LLM / 推荐服务。"""
    calls = []
    monkeypatch.setattr(AgentCoordinator, "_initialized", True)
    monkeypatch.setattr(
        AgentCoordinator,
        "get_agent",
        classmethod(lambda cls, role: _StubRoleAgent(role, calls)),
    )
    return calls


class TestProcessOrchestrated:
    def test_result_shape(self, stub_coordinator):
        result = asyncio.run(
            AgentCoordinator.process_orchestrated(
                "对比人工智能和计算机专业",
                {"retrieval_context": "证据", "sources": [{"page": 1}]},
            )
        )

        assert result["mode"] == "orchestrate"
        assert result["orchestration"] == "dag"
        assert result["answer"] == "编排生成答案"
        assert result["final_result"]["status"] == "success"
        assert [task["name"] for task in result["plan"]["subtasks"]] == [
            "检索信息",
            "分析对比",
            "生成答案",
        ]
        assert result["plan"]["final_task"] == result["plan"]["subtasks"][-1]["id"]
        assert set(result["execution"]) == {task["id"] for task in result["plan"]["subtasks"]}

    def test_seeds_retrieval_context_into_subtasks(self, stub_coordinator):
        asyncio.run(
            AgentCoordinator.process_orchestrated(
                "对比人工智能和计算机专业", {"retrieval_context": "证据"}
            )
        )
        # 每个节点的入参都带上了主链路检索结果，检索节点据此透传证据。
        assert all(payload["retrieval_context"] == "证据" for _, payload in stub_coordinator)

    def test_generates_answer_when_sink_has_none(self, stub_coordinator):
        # 普通提问的编排计划只有一个检索节点，必须用证据补一次生成。
        result = asyncio.run(
            AgentCoordinator.process_orchestrated("学分要求是多少", {"retrieval_context": "证据"})
        )

        assert result["answer"] == "编排生成答案"
        assert len(result["plan"]["subtasks"]) == 1

    def test_returns_empty_answer_without_evidence(self, stub_coordinator):
        result = asyncio.run(AgentCoordinator.process_orchestrated("学分要求是多少", {}))

        assert result["answer"] == ""
        assert result["mode"] == "orchestrate"

    def test_failed_task_does_not_raise(self, monkeypatch):
        monkeypatch.setattr(AgentCoordinator, "_initialized", True)

        class _Boom:
            def process(self, input_data):
                raise RuntimeError("智能体崩溃")

        monkeypatch.setattr(AgentCoordinator, "get_agent", classmethod(lambda cls, role: _Boom()))

        result = asyncio.run(
            AgentCoordinator.process_orchestrated("对比A和B", {"retrieval_context": "证据"})
        )

        assert result["mode"] == "orchestrate"
        assert result["answer"] == ""
