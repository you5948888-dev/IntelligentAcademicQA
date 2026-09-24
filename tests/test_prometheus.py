"""monitoring/prometheus.py 指标采集与监控装饰器（用 before/after 增量断言，确定性）单测。"""

import asyncio

import pytest

from app.monitoring.prometheus import (
    AGENT_CALL_COUNT,
    CACHE_HIT_COUNT,
    CACHE_MISS_COUNT,
    LLM_CALL_COUNT,
    RAG_QUERY_COUNT,
    REQUEST_COUNT,
    TOOL_CALL_COUNT,
    get_metrics,
    get_metrics_content_type,
    monitor_llm,
    monitor_request,
    monitor_tool,
    track_agent_call,
    track_cache_hit,
    track_cache_miss,
    track_llm_call,
    track_rag_query,
    track_request,
    track_tool_call,
)


class TestTrackFunctions:
    def test_track_request_increments(self):
        b = REQUEST_COUNT.labels(method="GET", endpoint="/health", status="200")._value.get()
        track_request("GET", "/health", 200, duration=0.01)
        a = REQUEST_COUNT.labels(method="GET", endpoint="/health", status="200")._value.get()
        assert a - b == 1.0

    def test_track_rag_query_increments(self):
        b = RAG_QUERY_COUNT.labels(mode="hybrid")._value.get()
        track_rag_query("hybrid", duration=0.1, doc_count=3)
        a = RAG_QUERY_COUNT.labels(mode="hybrid")._value.get()
        assert a - b == 1.0

    def test_track_llm_call_increments(self):
        b = LLM_CALL_COUNT.labels(model="qwen", function="invoke")._value.get()
        track_llm_call("qwen", "invoke", 0.2)
        a = LLM_CALL_COUNT.labels(model="qwen", function="invoke")._value.get()
        assert a - b == 1.0

    def test_track_tool_call_increments(self):
        b = TOOL_CALL_COUNT.labels(tool_name="search", status="success")._value.get()
        track_tool_call("search", "success", 0.05)
        a = TOOL_CALL_COUNT.labels(tool_name="search", status="success")._value.get()
        assert a - b == 1.0

    def test_track_agent_call_increments(self):
        b = AGENT_CALL_COUNT.labels(agent_type="qa", mode="auto")._value.get()
        track_agent_call("qa", "auto")
        a = AGENT_CALL_COUNT.labels(agent_type="qa", mode="auto")._value.get()
        assert a - b == 1.0

    def test_track_cache_hit_and_miss(self):
        bh = CACHE_HIT_COUNT.labels(cache_type="redis")._value.get()
        bm = CACHE_MISS_COUNT.labels(cache_type="redis")._value.get()
        track_cache_hit("redis")
        track_cache_miss("redis")
        assert CACHE_HIT_COUNT.labels(cache_type="redis")._value.get() - bh == 1.0
        assert CACHE_MISS_COUNT.labels(cache_type="redis")._value.get() - bm == 1.0


class TestMetricsOutput:
    def test_get_metrics_returns_prometheus_format(self):
        data = get_metrics()
        assert b"http_requests_total" in data
        assert b"rag_query_total" in data

    def test_get_metrics_content_type(self):
        assert get_metrics_content_type() == "text/plain; version=0.0.4; charset=utf-8"


class TestDecorators:
    def test_monitor_llm_success(self):
        @monitor_llm("m1", "f1")
        def work():
            return "ok"

        b = LLM_CALL_COUNT.labels(model="m1", function="f1")._value.get()
        assert work() == "ok"
        a = LLM_CALL_COUNT.labels(model="m1", function="f1")._value.get()
        assert a - b == 1.0

    def test_monitor_llm_error_still_tracks(self):
        @monitor_llm("m2", "f2")
        def boom():
            raise ValueError("bad")

        b = LLM_CALL_COUNT.labels(model="m2", function="f2")._value.get()
        with pytest.raises(ValueError):
            boom()
        a = LLM_CALL_COUNT.labels(model="m2", function="f2")._value.get()
        assert a - b == 1.0

    def test_monitor_tool_success(self):
        @monitor_tool("tool_x")
        def work():
            return "ok"

        b = TOOL_CALL_COUNT.labels(tool_name="tool_x", status="success")._value.get()
        assert work() == "ok"
        a = TOOL_CALL_COUNT.labels(tool_name="tool_x", status="success")._value.get()
        assert a - b == 1.0

    def test_monitor_tool_error_status(self):
        @monitor_tool("tool_y")
        def boom():
            raise RuntimeError("bad")

        b_err = TOOL_CALL_COUNT.labels(tool_name="tool_y", status="error")._value.get()
        with pytest.raises(RuntimeError):
            boom()
        a_err = TOOL_CALL_COUNT.labels(tool_name="tool_y", status="error")._value.get()
        assert a_err - b_err == 1.0

    def test_monitor_request_success(self):
        @monitor_request("/api/test")
        async def handler():
            return {"ok": True}

        b = REQUEST_COUNT.labels(method="POST", endpoint="/api/test", status="200")._value.get()
        assert asyncio.run(handler()) == {"ok": True}
        a = REQUEST_COUNT.labels(method="POST", endpoint="/api/test", status="200")._value.get()
        assert a - b == 1.0

    def test_monitor_request_error(self):
        @monitor_request("/api/boom")
        async def handler():
            raise RuntimeError("bad")

        b = REQUEST_COUNT.labels(method="POST", endpoint="/api/boom", status="500")._value.get()
        with pytest.raises(RuntimeError):
            asyncio.run(handler())
        a = REQUEST_COUNT.labels(method="POST", endpoint="/api/boom", status="500")._value.get()
        assert a - b == 1.0
