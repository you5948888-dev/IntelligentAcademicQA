"""链路追踪模块的纯逻辑单测（Span/Trace/Tracer）。"""

import pytest

from app.monitoring.tracing import Span, Trace, Tracer, get_tracer, trace_span


class TestSpan:
    def test_duration(self):
        span = Span(trace_id="t", span_id="s", parent_id=None, name="n", start_time=1.0)
        assert span.duration is None
        span.end_time = 3.0
        assert span.duration == 2.0

    def test_to_dict(self):
        span = Span(trace_id="t", span_id="s", parent_id="p", name="n", start_time=1.0)
        span.end_time = 3.0
        d = span.to_dict()
        assert d["parent_id"] == "p"
        assert d["duration_ms"] == 2000.0
        assert d["name"] == "n"


class TestTrace:
    def test_duration_empty_is_zero(self):
        trace = Trace(trace_id="t")
        assert trace.duration == 0.0

    def test_duration_uses_max_span_end(self):
        trace = Trace(trace_id="t", start_time=1.0)
        trace.spans.append(
            Span(trace_id="t", span_id="a", parent_id=None, name="a", start_time=1.0, end_time=4.0)
        )
        assert trace.duration == 3.0

    def test_to_dict_span_count(self):
        trace = Trace(trace_id="t")
        trace.spans.append(
            Span(trace_id="t", span_id="a", parent_id=None, name="a", start_time=1.0, end_time=2.0)
        )
        assert trace.to_dict()["span_count"] == 1


class TestTracer:
    def test_start_trace_sets_current(self):
        tracer = Tracer()
        tid = tracer.start_trace("req")
        assert tracer.get_current_trace().trace_id == tid
        assert tracer.get_trace(tid) is not None

    def test_nested_spans_parent_child(self):
        tracer = Tracer()
        tracer.start_trace()
        with tracer.start_span("parent") as parent:
            with tracer.start_span("child") as child:
                assert child.parent_id == parent.span_id
        trace = tracer.get_current_trace()
        assert len(trace.spans) == 2
        # 父子跨度均有结束时间。
        assert all(s.end_time is not None for s in trace.spans)

    def test_start_span_auto_starts_trace(self):
        tracer = Tracer()
        assert tracer.get_current_trace() is None
        with tracer.start_span("auto"):
            assert tracer.get_current_trace() is not None

    def test_add_event_and_attributes(self):
        tracer = Tracer()
        with tracer.start_span("s") as span:
            span.set_attribute("q", "x")
            tracer.add_event("hit", {"n": 1})
        assert span.attributes["q"] == "x"
        assert tracer.get_current_trace().spans[0].events[0]["name"] == "hit"

    def test_exception_records_and_reraises(self):
        tracer = Tracer()
        with pytest.raises(ValueError):
            with tracer.start_span("boom"):
                raise ValueError("bad")
        span = tracer.get_current_trace().spans[0]
        assert span.attributes.get("error") is True
        assert "bad" in span.attributes.get("error_message", "")

    def test_clear(self):
        tracer = Tracer()
        tracer.start_trace()
        assert tracer.get_all_traces()
        tracer.clear()
        assert tracer.get_all_traces() == []
        assert tracer.get_current_trace() is None


def test_span_set_attribute():
    span = Span(trace_id="t", span_id="s", parent_id=None, name="n", start_time=1.0)
    span.set_attribute("k", "v")
    assert span.attributes["k"] == "v"


def test_get_tracer_singleton_and_trace_span(monkeypatch):
    import app.monitoring.tracing as tracing_mod

    fresh = Tracer()
    monkeypatch.setattr(tracing_mod, "_tracer", fresh)
    assert get_tracer() is fresh
    with trace_span("outer") as outer:
        with trace_span("inner") as inner:
            assert inner.parent_id == outer.span_id

    # 通过全局作用用 trace_span 自动开启 trace。
    assert get_tracer().get_current_trace() is not None
