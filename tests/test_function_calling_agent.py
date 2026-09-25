"""FunctionCallingAgent 的确定性单测。

LLM 与工具注册表全部桩注入：不加载真实模型、不触达网络与数据库。
覆盖：
- 工具 schema 为空时降级为普通生成
- 工具调用循环（解析、执行、失败兜底、结果截断、达到最大轮次）
- LLM 原生 chat_with_tools 分支
- 提示词/消息构建与 LLM 调用异常兜底
"""

import json

import pytest

import app.agents.function_calling_agent as fca
from app.agents.function_calling_agent import (
    FunctionCallingAgent,
    run_function_calling_agent,
)

_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_knowledge_base",
        "description": "检索知识库",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "检索关键词"}},
            "required": ["query"],
        },
    },
}


class _StubLLM:
    """按调用次序返回预设响应的 LLM 桩（响应耗尽后重复最后一条）。"""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        if len(self.responses) == 1:
            item = self.responses[0]
        else:
            item = self.responses[min(len(self.prompts) - 1, len(self.responses) - 1)]
        if isinstance(item, Exception):
            raise item
        return item


class _NativeToolLLM:
    """实现 chat_with_tools 的 LLM 桩，验证原生工具调用分支。"""

    def __init__(self, response):
        self.response = response
        self.calls = []

    def chat_with_tools(self, messages, tools):
        self.calls.append({"messages": messages, "tools": tools})
        return self.response


def _tool_call_text(tool="search_knowledge_base", args=None, reply=None):
    """构造带 tool_call 代码块的 LLM 文本响应。"""
    body = json.dumps({"tool": tool, "args": args if args is not None else {"query": "学分"}})
    text = f"```tool_call\n{body}\n```"
    return f"{reply}\n\n{text}" if reply else text


@pytest.fixture
def stub_tools(monkeypatch):
    """替换工具注册表：返回固定 schema，并记录工具执行调用。"""
    recorded = {"calls": [], "result": "工具结果", "error": None}

    monkeypatch.setattr(
        fca.ToolRegistry, "get_schemas", classmethod(lambda cls: [dict(_TOOL_SCHEMA)])
    )

    def fake_execute(cls, name, **kwargs):
        recorded["calls"].append({"name": name, "args": kwargs})
        if recorded["error"] is not None:
            raise recorded["error"]
        return recorded["result"]

    monkeypatch.setattr(fca.ToolRegistry, "execute_tool", classmethod(fake_execute))
    return recorded


@pytest.fixture
def no_tools(monkeypatch):
    """注册表为空：走降级分支。"""
    monkeypatch.setattr(fca.ToolRegistry, "get_schemas", classmethod(lambda cls: []))


@pytest.fixture
def stub_llm(monkeypatch):
    """安装 LLM 桩并返回它。"""

    def _install(llm):
        monkeypatch.setattr(fca.LLMFactory, "get_llm", lambda: llm)
        return llm

    return _install


class TestResolveLlm:
    def test_llm_is_resolved_lazily_and_cached(self, stub_llm):
        llm = stub_llm(_StubLLM("答案"))
        agent = FunctionCallingAgent()

        assert agent.llm is None
        assert agent._get_llm() is llm
        assert agent._get_llm() is llm


class TestSimpleMode:
    def test_falls_back_when_no_tools_registered(self, no_tools, stub_llm):
        stub_llm(_StubLLM("普通回答"))

        result = FunctionCallingAgent().run("学分要求")

        assert result == {"answer": "普通回答", "tool_calls": [], "mode": "simple"}

    def test_simple_generate_includes_history(self, stub_llm):
        llm = stub_llm(_StubLLM("答案"))

        FunctionCallingAgent()._simple_generate(
            "学分要求", [{"role": "user", "content": "上一轮问题"}]
        )

        assert "对话历史" in llm.prompts[0]
        assert "上一轮问题" in llm.prompts[0]

    def test_simple_generate_handles_llm_failure(self, stub_llm):
        stub_llm(_StubLLM(RuntimeError("模型挂了")))

        result = FunctionCallingAgent()._simple_generate("学分要求")

        assert result["mode"] == "simple"
        assert result["answer"].startswith("抱歉，处理失败")
        assert "模型挂了" in result["answer"]


class TestBuildMessages:
    def test_system_history_and_query_are_composed(self):
        history = [{"role": "user", "content": f"第{i}轮"} for i in range(8)]

        messages = FunctionCallingAgent()._build_messages("当前问题", history)

        assert messages[0]["role"] == "system"
        # 仅保留最近 6 条历史，避免超长上下文。
        assert [m["content"] for m in messages[1:-1]] == [f"第{i}轮" for i in range(2, 8)]
        assert messages[-1] == {"role": "user", "content": "当前问题"}

    def test_missing_history_is_tolerated(self):
        messages = FunctionCallingAgent()._build_messages("当前问题")

        assert [m["role"] for m in messages] == ["system", "user"]

    def test_prompt_with_tools_lists_name_description_and_params(self):
        prompt = FunctionCallingAgent()._build_prompt_with_tools(
            [{"role": "user", "content": "学分要求"}], [dict(_TOOL_SCHEMA)]
        )

        assert "search_knowledge_base" in prompt
        assert "检索知识库" in prompt
        assert "query: 检索关键词" in prompt
        assert "用户问题: 学分要求" in prompt


class TestParseLlmResponse:
    def test_extracts_tool_call(self):
        parsed = FunctionCallingAgent()._parse_llm_response(
            _tool_call_text(args={"query": "学分要求"})
        )

        assert parsed["content"] is None
        tool_call = parsed["tool_calls"][0]
        assert tool_call["id"].startswith("call_")
        assert tool_call["function"]["name"] == "search_knowledge_base"
        assert json.loads(tool_call["function"]["arguments"]) == {"query": "学分要求"}

    def test_invalid_json_falls_back_to_plain_content(self):
        response = "```tool_call\n{不是合法JSON}\n```"

        parsed = FunctionCallingAgent()._parse_llm_response(response)

        assert parsed == {"content": response, "tool_calls": None}

    def test_without_tool_call_block_returns_content(self):
        parsed = FunctionCallingAgent()._parse_llm_response("直接回答")

        assert parsed == {"content": "直接回答", "tool_calls": None}


class TestCallLlmWithTools:
    def test_prefers_native_chat_with_tools(self, stub_llm):
        llm = stub_llm(_NativeToolLLM({"content": "原生工具回答", "tool_calls": None}))

        response = FunctionCallingAgent()._call_llm_with_tools([{"role": "user"}], [_TOOL_SCHEMA])

        assert response["content"] == "原生工具回答"
        assert llm.calls[0]["tools"] == [_TOOL_SCHEMA]

    def test_llm_failure_is_converted_to_message(self, stub_llm):
        stub_llm(_StubLLM(RuntimeError("连接超时")))

        response = FunctionCallingAgent()._call_llm_with_tools([{"role": "user"}], [_TOOL_SCHEMA])

        assert response["tool_calls"] is None
        assert "连接超时" in response["content"]

    def test_call_llm_failure_is_converted_to_message(self, stub_llm):
        stub_llm(_StubLLM(RuntimeError("连接超时")))

        response = FunctionCallingAgent()._call_llm([{"role": "user", "content": "问题"}])

        assert response["content"].startswith("抱歉，处理失败")


class TestRunWithoutToolCall:
    def test_plain_answer_ends_loop(self, stub_tools, stub_llm):
        llm = stub_llm(_StubLLM("直接回答"))

        result = FunctionCallingAgent().run("学分要求")

        assert result == {"answer": "直接回答", "tool_calls": [], "mode": "function_calling"}
        assert len(llm.prompts) == 1
        assert stub_tools["calls"] == []


class TestRunWithToolCalls:
    def test_executes_tool_then_returns_final_answer(self, stub_tools, stub_llm):
        stub_tools["result"] = "知识库片段"
        stub_llm(_StubLLM(_tool_call_text(), "最终答案"))

        result = FunctionCallingAgent().run("学分要求")

        assert result["mode"] == "function_calling"
        assert result["answer"] == "最终答案"
        assert stub_tools["calls"] == [{"name": "search_knowledge_base", "args": {"query": "学分"}}]
        assert result["tool_calls"] == [
            {"tool": "search_knowledge_base", "args": {"query": "学分"}, "result": "知识库片段"}
        ]

    def test_long_tool_result_is_truncated(self, stub_tools, stub_llm):
        stub_tools["result"] = "长" * 300
        stub_llm(_StubLLM(_tool_call_text(), "最终答案"))

        result = FunctionCallingAgent().run("学分要求")

        recorded = result["tool_calls"][0]["result"]
        assert recorded == "长" * 200 + "..."
        assert len(recorded) == 203

    def test_tool_failure_is_recorded_and_loop_continues(self, stub_tools, stub_llm):
        stub_tools["error"] = RuntimeError("工具炸了")
        stub_llm(_StubLLM(_tool_call_text(), "最终答案"))

        result = FunctionCallingAgent().run("学分要求")

        assert result["answer"] == "最终答案"
        assert result["tool_calls"][0]["result"] == "工具执行失败: 工具炸了"

    def test_stops_at_max_tool_calls(self, stub_tools, stub_llm):
        llm = stub_llm(_StubLLM(_tool_call_text(), _tool_call_text(), "兜底答案"))

        result = FunctionCallingAgent().run("学分要求", max_tool_calls=2)

        assert len(result["tool_calls"]) == 2
        assert result["answer"] == "兜底答案"
        # 2 轮工具调用 + 1 次最终汇总生成。
        assert len(llm.prompts) == 3

    def test_native_tool_response_short_circuits(self, stub_tools, stub_llm):
        stub_llm(_NativeToolLLM({"content": "原生回答", "tool_calls": None}))

        result = FunctionCallingAgent().run("学分要求")

        assert result["answer"] == "原生回答"
        assert stub_tools["calls"] == []


class TestConvenienceFunction:
    def test_run_function_calling_agent(self, no_tools, stub_llm):
        stub_llm(_StubLLM("答案"))

        assert run_function_calling_agent("学分要求")["answer"] == "答案"
