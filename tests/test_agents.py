"""智能体路由器复杂度评分与开关模式的纯逻辑单测（默认配置 + monkeypatch 配置）。"""

import app.agents.router as router_module
from app.agents import AgentRouter


class TestComplexity:
    def test_simple_query_low_score(self):
        assert AgentRouter.calculate_complexity("学分要求") < 0.6
        assert AgentRouter.calculate_complexity("住宿费多少") < 0.6

    def test_length_factor_increases_score(self):
        # 长度>60 比 >30 更高；长问题按规则累加。
        long_q = "人工智能专业人才培养方案中的毕业学分要求" * 4  # 明确超过 60 字。
        assert len(long_q) > 60
        assert AgentRouter.calculate_complexity(long_q) > AgentRouter.calculate_complexity(
            "人工智能专业毕业学分要求"
        )

    def test_multi_entity_and_keyword(self):
        # 对比/多实体使复杂度升高到至少 0.6。
        assert AgentRouter.calculate_complexity("对比人工智能和计算机专业的区别") >= 0.6

    def test_score_capped_at_one(self):
        # 多项叠加后封顶 1.0，不越界。
        q = "为什么人工智能专业和软件工程专业在培养方案上的区别和优缺点究竟该如何分析和总结"
        score = AgentRouter.calculate_complexity(q)
        assert 0.0 <= score <= 1.0

    def test_multiple_question_marks_bonus(self):
        # 全角问号也计入个数。
        assert "？" in "你选哪个专业？还有你说的学分要求？"
        with_marks = AgentRouter.calculate_complexity("你选哪个？还有要求？")
        assert with_marks > 0


class TestShouldUseAgents:
    def test_disabled_default_false(self, monkeypatch):
        # 配置未开启多智能体 → 恒 false。
        monkeypatch.setattr(router_module, "get_config", lambda *a, **k: {})
        assert AgentRouter.should_use_agents("对比人工智能和计算机的区别") is False

    def test_mode_never(self, monkeypatch):
        monkeypatch.setattr(
            router_module,
            "get_config",
            lambda *a, **k: {"enabled": True, "mode": "never"},
        )
        assert AgentRouter.should_use_agents("非常简单") is False

    def test_mode_always(self, monkeypatch):
        monkeypatch.setattr(
            router_module,
            "get_config",
            lambda *a, **k: {"enabled": True, "mode": "always"},
        )
        assert AgentRouter.should_use_agents("学分") is True

    def test_auto_uses_threshold(self, monkeypatch):
        # auto 模式：低复杂度问题不启用。
        monkeypatch.setattr(
            router_module,
            "get_config",
            lambda *a, **k: {"enabled": True, "mode": "auto", "complexity_threshold": 0.6},
        )
        assert AgentRouter.should_use_agents("学分要求") is False
        # 高复杂度问题启用。
        assert AgentRouter.should_use_agents("对比人工智能和计算机专业的区别和优缺点") is True


def test_get_routing_info_shape():
    info = AgentRouter.get_routing_info("对比两专业")
    assert {"query", "complexity", "use_agents", "enabled_agents", "mode"} <= set(info)
    assert info["query"] == "对比两专业"
    assert isinstance(info["complexity"], float)


def test_get_enabled_agents_default(monkeypatch):
    # 显式桩注入：无 multi_agent 配置时默认只启用 qa，避免受真实 config.yaml 影响。
    monkeypatch.setattr(router_module, "get_config", lambda *a, **k: {})
    assert AgentRouter.get_enabled_agents() == ["qa"]


def _config_stub(values):
    """支持点号路径的 get_config 桩。"""

    def get_config(key, default=None):
        if key in values:
            return values[key]
        node = values
        for part in key.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    return get_config


_MULTI_AGENT_CONFIG = {
    "multi_agent": {
        "enabled": True,
        "mode": "auto",
        "complexity_threshold": 0.6,
        "orchestration": "dag",
        "enabled_agents": ["qa", "reviewer"],
    }
}


class TestOrchestrationMode:
    def test_defaults_to_sequential(self, monkeypatch):
        monkeypatch.setattr(router_module, "get_config", lambda *a, **k: {})
        assert AgentRouter.get_orchestration() == "sequential"

    def test_reads_configured_mode(self, monkeypatch):
        monkeypatch.setattr(router_module, "get_config", _config_stub(_MULTI_AGENT_CONFIG))
        assert AgentRouter.get_orchestration() == "dag"

    def test_invalid_mode_falls_back(self, monkeypatch):
        # 未知取值必须回退，避免配置写错导致主链路选不出生成方式。
        monkeypatch.setattr(router_module, "get_config", lambda *a, **k: "parallel")
        assert AgentRouter.get_orchestration() == "sequential"


class TestExecutionPlan:
    def test_simple_query_plan(self, monkeypatch):
        monkeypatch.setattr(router_module, "get_config", _config_stub(_MULTI_AGENT_CONFIG))

        plan = AgentRouter.get_execution_plan("学分要求")

        assert plan == {
            "use_agents": False,
            "mode": "auto",
            "orchestration": "dag",
            "complexity": 0.0,
            "enabled_agents": ["qa", "reviewer"],
        }

    def test_complex_query_enables_agents(self, monkeypatch):
        monkeypatch.setattr(router_module, "get_config", _config_stub(_MULTI_AGENT_CONFIG))

        plan = AgentRouter.get_execution_plan(
            "对比人工智能和计算机专业有什么区别？该如何分析和总结？"
        )

        assert plan["use_agents"] is True
        assert plan["orchestration"] == "dag"

    def test_disabled_config_keeps_rag(self, monkeypatch):
        monkeypatch.setattr(router_module, "get_config", lambda *a, **k: {})

        plan = AgentRouter.get_execution_plan("对比人工智能和计算机专业有什么区别？")

        assert plan["use_agents"] is False
        assert plan["orchestration"] == "sequential"
