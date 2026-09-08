"""链路追踪模块。

实现请求链路追踪：
- 请求ID追踪
- 耗时统计
- 调用链可视化
"""

import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, List

from ..core import get_logger

logger = get_logger(__name__)


@dataclass
class Span:
    """追踪跨度。"""

    trace_id: str
    span_id: str
    parent_id: str | None
    name: str
    start_time: float
    end_time: float | None = None
    attributes: Dict[str, Any] = field(default_factory=dict)
    events: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def duration(self) -> float | None:
        """计算持续时间。"""
        if self.end_time:
            return self.end_time - self.start_time
        return None

    def set_attribute(self, key: str, value: Any) -> None:
        """设置一个追踪属性（与文档示例保持一致）。"""

        self.attributes[key] = value

    def add_event(self, name: str, attributes: Dict[str, Any] = None) -> None:
        """记录一个事件到当前跨度。"""

        self.events.append({"name": name, "timestamp": time.time(), "attributes": attributes or {}})

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "name": self.name,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration_ms": round(self.duration * 1000, 2) if self.duration else None,
            "attributes": self.attributes,
            "events": self.events,
        }


@dataclass
class Trace:
    """追踪记录。"""

    trace_id: str
    spans: List[Span] = field(default_factory=list)
    start_time: float = field(default_factory=time.time)

    @property
    def duration(self) -> float:
        """计算总持续时间。"""
        if self.spans:
            end_time = max(s.end_time or time.time() for s in self.spans)
            return end_time - self.start_time
        return 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "duration_ms": round(self.duration * 1000, 2),
            "span_count": len(self.spans),
            "spans": [s.to_dict() for s in self.spans],
        }


class Tracer:
    """链路追踪器。

    使用示例：
        tracer = Tracer()

        with tracer.start_span("处理请求") as span:
            span.set_attribute("query", "什么是RAG？")

            with tracer.start_span("检索") as child_span:
                # 检索逻辑
                pass
    """

    def __init__(self):
        """初始化追踪器。"""
        self.traces: Dict[str, Trace] = {}
        self.current_trace: Trace | None = None
        self.current_span: Span | None = None
        self.logger = get_logger("tracer")

    def start_trace(self, name: str = "request") -> str:
        """开始新的追踪。"""
        trace_id = str(uuid.uuid4())[:8]
        self.current_trace = Trace(trace_id=trace_id)
        self.traces[trace_id] = self.current_trace
        self.logger.debug(f"开始追踪: {trace_id}")
        return trace_id

    @contextmanager
    def start_span(self, name: str, attributes: Dict[str, Any] = None):
        """开始新的跨度。"""
        if self.current_trace is None:
            self.start_trace()

        span_id = str(uuid.uuid4())[:8]
        parent_id = self.current_span.span_id if self.current_span else None

        span = Span(
            trace_id=self.current_trace.trace_id,
            span_id=span_id,
            parent_id=parent_id,
            name=name,
            start_time=time.time(),
            attributes=attributes or {},
        )

        # 保存父跨度
        parent_span = self.current_span
        self.current_span = span

        try:
            yield span
        except Exception as e:
            span.attributes["error"] = True
            span.attributes["error_message"] = str(e)
            raise
        finally:
            span.end_time = time.time()
            self.current_trace.spans.append(span)
            self.current_span = parent_span

    def add_event(self, name: str, attributes: Dict[str, Any] = None):
        """添加事件。"""
        if self.current_span:
            event = {
                "name": name,
                "timestamp": time.time(),
                "attributes": attributes or {},
            }
            self.current_span.events.append(event)

    def get_current_trace(self) -> Trace | None:
        """获取当前追踪。"""
        return self.current_trace

    def get_trace(self, trace_id: str) -> Trace | None:
        """获取指定追踪。"""
        return self.traces.get(trace_id)

    def get_all_traces(self) -> List[Trace]:
        """获取所有追踪。"""
        return list(self.traces.values())

    def clear(self):
        """清空追踪记录。"""
        self.traces.clear()
        self.current_trace = None
        self.current_span = None


# 全局追踪器实例
_tracer: Tracer | None = None


def get_tracer() -> Tracer:
    """获取追踪器实例。"""
    global _tracer
    if _tracer is None:
        _tracer = Tracer()
    return _tracer


@contextmanager
def trace_span(name: str, attributes: Dict[str, Any] = None):
    """追踪跨度上下文管理器。"""
    tracer = get_tracer()
    with tracer.start_span(name, attributes) as span:
        yield span
