"""app/workflow/__init__.py 工作流编排确定性单测。"""

import pytest

from app.core.exceptions import NotFoundException, ValidationException
from app.workflow import (
    BaseNode,
    ConditionNode,
    NodeResult,
    NodeType,
    ProcessNode,
    Workflow,
    WorkflowEngine,
    get_workflow_engine,
)


@pytest.fixture
def reset_engine():
    """重置 WorkflowEngine 单例与已注册工作流，避免测试间污染。"""
    WorkflowEngine._instance = None
    WorkflowEngine._workflows = {}
    yield
    WorkflowEngine._instance = None
    WorkflowEngine._workflows = {}


class TestNodeTypeAndResult:
    def test_node_type_values(self):
        assert NodeType.START == "start"
        assert NodeType.END == "end"
        assert NodeType.PROCESS == "process"
        assert NodeType.CONDITION == "condition"
        assert NodeType.PARALLEL == "parallel"

    def test_node_result_defaults(self):
        r = NodeResult(node_id="n1", status="success")
        assert r.data == {}
        assert r.error is None


class TestBaseNode:
    def test_abstract_cannot_instantiate(self):
        with pytest.raises(TypeError):
            BaseNode("n1", NodeType.PROCESS)  # type: ignore[abstract]

    def test_attributes(self):
        class _N(BaseNode):
            def execute(self, context):
                return NodeResult(node_id=self.node_id, status="success")

        n = _N("n1", NodeType.PROCESS)
        assert n.node_id == "n1"
        assert n.node_type == NodeType.PROCESS


class TestProcessNode:
    def test_success(self):
        node = ProcessNode("p1", lambda ctx: {"result": ctx["x"] * 2})
        result = node.execute({"x": 21})
        assert result.status == "success"
        assert result.data == {"result": 42}
        assert result.node_id == "p1"

    def test_error(self):
        def bad(ctx):
            raise ValueError("boom")

        node = ProcessNode("p1", bad)
        result = node.execute({})
        assert result.status == "error"
        assert result.error == "boom"
        assert result.data == {}


class TestConditionNode:
    def test_true_branch(self):
        node = ConditionNode("c1", lambda ctx: ctx["ok"], "yes", "no")
        result = node.execute({"ok": True})
        assert result.status == "success"
        assert result.data["next_node"] == "yes"
        assert result.data["condition_result"] is True

    def test_false_branch(self):
        node = ConditionNode("c1", lambda ctx: False, "yes", "no")
        result = node.execute({})
        assert result.data["next_node"] == "no"
        assert result.data["condition_result"] is False

    def test_error(self):
        def bad(ctx):
            raise RuntimeError("cond-fail")

        node = ConditionNode("c1", bad, "yes", "no")
        result = node.execute({})
        assert result.status == "error"
        assert result.error == "cond-fail"


class TestWorkflow:
    def test_add_and_start_node(self):
        wf = Workflow("wf1")
        wf.add_node(ProcessNode("p1", lambda ctx: {"n": 1}))
        wf.set_start_node("p1")
        assert wf.start_node_id == "p1"

    def test_set_start_unknown_raises(self):
        wf = Workflow("wf1")
        with pytest.raises(ValidationException):
            wf.set_start_node("missing")

    def test_add_end_unknown_raises(self):
        wf = Workflow("wf1")
        with pytest.raises(ValidationException):
            wf.add_end_node("missing")

    def test_execute_no_start_raises(self):
        wf = Workflow("wf1")
        wf.add_node(ProcessNode("p1", lambda ctx: {}))
        with pytest.raises(ValidationException):
            wf.execute({})

    def test_execute_simple_chain(self):
        wf = Workflow("wf1")
        wf.add_node(ProcessNode("p1", lambda ctx: {"a": ctx["a"] + 1, "next_node": "p2"}))
        wf.add_node(ProcessNode("p2", lambda ctx: {"b": ctx["a"] * 2, "next_node": "end"}))
        wf.add_node(ProcessNode("end", lambda ctx: {"done": True}))
        wf.set_start_node("p1")
        wf.add_end_node("end")

        out = wf.execute({"a": 1})
        assert out["workflow"] == "wf1"
        assert [r["node_id"] for r in out["results"]] == ["p1", "p2"]
        assert out["context"]["b"] == 4

    def test_execute_condition_branch(self):
        wf = Workflow("wf1")
        wf.add_node(ProcessNode("start", lambda ctx: {"next_node": "check"}))
        wf.add_node(ConditionNode("check", lambda ctx: ctx["pass"], "done", "retry"))
        wf.add_node(ProcessNode("done", lambda ctx: {"next_node": "end"}))
        wf.add_node(ProcessNode("retry", lambda ctx: {"next_node": "end"}))
        wf.add_node(ProcessNode("end", lambda ctx: {"finished": True}))
        wf.set_start_node("start")
        wf.add_end_node("end")

        out = wf.execute({"pass": True})
        ids = [r["node_id"] for r in out["results"]]
        assert ids == ["start", "check", "done"]

    def test_execute_node_error_breaks(self):
        def bad(ctx):
            raise ValueError("x")

        wf = Workflow("wf1")
        wf.add_node(ProcessNode("p1", lambda ctx: {"next_node": "p2"}))
        wf.add_node(ProcessNode("p2", bad))
        wf.add_node(ProcessNode("end", lambda ctx: {"done": True}))
        wf.set_start_node("p1")
        wf.add_end_node("end")

        out = wf.execute({})
        assert [r["status"] for r in out["results"]] == ["success", "error"]

    def test_execute_missing_node_raises(self):
        wf = Workflow("wf1")
        wf.add_node(ProcessNode("p1", lambda ctx: {"next_node": "ghost"}))
        wf.set_start_node("p1")

        out = wf.execute({})  # 下一节点不存在 -> 结束而非抛错
        assert [r["node_id"] for r in out["results"]] == ["p1"]


class TestWorkflowEngine:
    def test_singleton(self):
        assert WorkflowEngine() is WorkflowEngine()

    def test_register_execute_get_list(self, reset_engine):
        wf = Workflow("wf1")
        wf.add_node(ProcessNode("p1", lambda ctx: {"v": 7, "next_node": "end"}))
        wf.add_node(ProcessNode("end", lambda ctx: {"done": True}))
        wf.set_start_node("p1")
        wf.add_end_node("end")

        WorkflowEngine.register_workflow(wf)
        assert WorkflowEngine.list_workflows() == ["wf1"]
        assert WorkflowEngine.get_workflow("wf1") is wf

        out = WorkflowEngine.execute("wf1", {})
        assert out["results"][0]["data"]["v"] == 7
        assert out["context"]["v"] == 7

    def test_execute_unknown_raises(self, reset_engine):
        with pytest.raises(NotFoundException):
            WorkflowEngine.execute("nope", {})

    def test_get_workflow_engine(self, reset_engine):
        assert get_workflow_engine() is WorkflowEngine()
