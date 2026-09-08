"""core/llm_factory.py LLM工厂/适配器（mock langchain SDK，确定性）单测。"""

import asyncio
import sys
import types

import pytest

import app.core.llm_factory as lf
from app.core.exceptions import LLMException
from app.core.llm_factory import (
    BaseLLM,
    LLMFactory,
    LLMProvider,
    OpenAILLM,
    TongyiLLM,
    get_llm,
)

# ---------------- Fake SDK 模块 ----------------


class _FakeTongyiClient:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def invoke(self, prompt, **kwargs):
        if prompt == "boom":
            raise RuntimeError("upstream down")
        return "tongyi-resp"

    async def ainvoke(self, prompt, **kwargs):
        return "async-resp"

    async def astream(self, prompt, **kwargs):
        yield "chunk1"
        yield "chunk2"


class _FakeOpenAIResult:
    def __init__(self, content):
        self.content = content


class _FakeOpenAIClient:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def invoke(self, messages, **kwargs):
        return _FakeOpenAIResult("openai-resp")

    async def ainvoke(self, messages, **kwargs):
        return _FakeOpenAIResult("async-openai")

    async def astream(self, messages, **kwargs):
        yield _FakeOpenAIResult("part-a")
        yield _FakeOpenAIResult("")


class _FakeHumanMessage:
    def __init__(self, **kwargs):
        self.content = kwargs.get("content")


@pytest.fixture
def patched_tongyi(monkeypatch):
    mod = types.SimpleNamespace(Tongyi=_FakeTongyiClient)
    monkeypatch.setitem(sys.modules, "langchain_community.llms.tongyi", mod)


@pytest.fixture
def patched_openai(monkeypatch):
    mod = types.SimpleNamespace(ChatOpenAI=_FakeOpenAIClient)
    monkeypatch.setitem(sys.modules, "langchain_openai", mod)
    mmod = types.SimpleNamespace(HumanMessage=_FakeHumanMessage)
    monkeypatch.setitem(sys.modules, "langchain_core.messages", mmod)


def _cfg(**kw):
    base = {
        "provider": "tongyi",
        "model": "qwen-max",
        "api_key": "k",
        "temperature": 0.5,
        "max_tokens": 100,
    }
    base.update(kw)
    return base


class TestBaseLLM:
    def test_get_model_info(self):
        # 抽象基类不可直接实例化，用 __new__ 绕过构造
        obj = TongyiLLM.__new__(TongyiLLM)
        obj.config = _cfg(model="m1")
        obj.model_name = "m1"
        info = BaseLLM.get_model_info(obj)
        assert info["provider"] == "tongyi"
        assert info["model"] == "m1"
        assert info["temperature"] == 0.5
        assert info["max_tokens"] == 100


class TestTongyiLLM:
    def test_init_success(self, patched_tongyi):
        llm = TongyiLLM(_cfg())
        assert llm.model_name == "qwen-max"
        assert llm.client is not None

    def test_init_missing_api_key_raises_llm_error(self, patched_tongyi):
        with pytest.raises(LLMException):
            TongyiLLM(_cfg(api_key=None))

    def test_init_import_error(self, monkeypatch):
        real = sys.modules.get("langchain_community.llms.tongyi")
        monkeypatch.setitem(sys.modules, "langchain_community.llms.tongyi", None)
        try:
            with pytest.raises(LLMException):
                TongyiLLM(_cfg())
        finally:
            monkeypatch.undo()
            if real:
                sys.modules["langchain_community.llms.tongyi"] = real

    def test_init_general_error(self, monkeypatch):
        def throwing():
            raise ValueError("client init failed")

        class _C:
            def __init__(self, **kw):
                raising_throwing()

        def raising_throwing():
            raise ValueError("client init failed")

        mod = types.SimpleNamespace(Tongyi=_C)
        monkeypatch.delitem(sys.modules, "langchain_community.llms.tongyi", raising=False)
        monkeypatch.setitem(sys.modules, "langchain_community.llms.tongyi", mod)
        with pytest.raises(LLMException):
            TongyiLLM(_cfg())

    def test_invoke_success(self, patched_tongyi):
        llm = TongyiLLM(_cfg())
        assert llm.invoke("hi") == "tongyi-resp"

    def test_invoke_error_wrapped(self, patched_tongyi):
        llm = TongyiLLM(_cfg())
        with pytest.raises(LLMException):
            llm.invoke("boom")

    def test_ainvoke(self, patched_tongyi):
        llm = TongyiLLM(_cfg())
        assert asyncio.run(llm.ainvoke("hi")) == "async-resp"

    def test_stream(self, patched_tongyi):
        llm = TongyiLLM(_cfg())

        async def collect():
            return [c async for c in llm.stream("hi")]

        assert asyncio.run(collect()) == ["chunk1", "chunk2"]


class TestOpenAILLM:
    def test_init_success(self, patched_openai):
        llm = OpenAILLM(_cfg(provider="openai"))
        assert llm.client is not None

    def test_init_missing_api_key_raises_llm_error(self, patched_openai):
        with pytest.raises(LLMException):
            OpenAILLM(_cfg(provider="openai", api_key=None))

    def test_invoke_success(self, patched_openai):
        llm = OpenAILLM(_cfg(provider="openai"))
        assert llm.invoke("hi") == "openai-resp"

    def test_ainvoke(self, patched_openai):
        llm = OpenAILLM(_cfg(provider="openai"))
        assert asyncio.run(llm.ainvoke("hi")) == "async-openai"

    def test_stream(self, patched_openai):
        llm = OpenAILLM(_cfg(provider="openai"))

        async def collect():
            return [c async for c in llm.stream("hi")]

        # 空 content 的块被过滤
        assert asyncio.run(collect()) == ["part-a"]


class TestLLMFactory:
    @pytest.fixture(autouse=True)
    def reset_factory(self, monkeypatch):
        monkeypatch.setattr(LLMFactory, "_instance", None)
        monkeypatch.setattr(LLMFactory, "_llm", None)
        monkeypatch.setattr(LLMFactory, "_initialized", False)
        yield
        monkeypatch.setattr(LLMFactory, "_instance", None)
        monkeypatch.setattr(LLMFactory, "_llm", None)
        monkeypatch.setattr(LLMFactory, "_initialized", False)

    def test_provider_enum_values(self):
        assert LLMProvider.TONGYI == "tongyi"
        assert LLMProvider.OPENAI == "openai"
        assert LLMProvider.CLAUDE == "claude"
        assert LLMProvider.LOCAL == "local"

    def test_create_llm_unsupported_provider(self):
        with pytest.raises(LLMException):
            LLMFactory._create_llm("unknown-provider", _cfg())

    def test_reset_clears_state(self, monkeypatch):
        LLMFactory._llm = object()
        LLMFactory._initialized = True
        _ = monkeypatch
        LLMFactory.reset()
        assert LLMFactory._llm is None
        assert LLMFactory._initialized is False

    def test_get_llm_auto_initializes(self, monkeypatch):
        stub = object()
        monkeypatch.setattr(LLMFactory, "_create_llm", lambda provider, cfg: stub)
        monkeypatch.setattr(
            lf.ConfigFactory,
            "get_section",
            lambda self, sec: {"provider": "tongyi", "api_key": "x"},
        )
        assert LLMFactory.get_llm() is stub
        assert LLMFactory._initialized is True

    def test_get_llm_helper(self, monkeypatch):
        stub = object()
        monkeypatch.setattr(LLMFactory, "get_llm", lambda: stub)
        assert get_llm() is stub
