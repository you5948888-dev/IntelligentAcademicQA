"""日志分析模块的确定性单测（绕过文件解析，直接构造 LogEntry / 临时日志文件）。"""

from datetime import datetime

from app.monitoring.log_analyzer import LogAnalyzer, LogEntry, PerformanceAnalyzer


def _entry(level="INFO", message="hello", extra=None):
    return LogEntry(
        timestamp=datetime(2026, 9, 8, 10, 30, 0),
        level=level,
        logger_name="pytest.handler",
        message=message,
        extra=extra,
    )


class TestLogEntry:
    def test_to_dict(self):
        d = _entry(extra={"k": 1}).to_dict()
        assert d["level"] == "INFO"
        assert d["extra"] == {"k": 1}
        assert "T" in d["timestamp"]  # isoformat


class TestParseLine:
    def setup_method(self):
        self.analyzer = LogAnalyzer()

    def test_valid_line(self):
        entry = self.analyzer._parse_line("2026-09-08 10:30:00 [ERROR] my.log: 出错了")
        assert entry is not None
        assert entry.level == "ERROR"
        assert entry.logger_name == "my.log"
        assert entry.message == "出错了"

    def test_invalid_line_returns_none(self):
        assert self.analyzer._parse_line("not a log line") is None
        assert self.analyzer._parse_line("") is None

    def test_now_line_kept_by_load(self, tmp_path):
        # 时间戳为"现在"，hours=24 的截止必然包含它。
        now = datetime.now()
        line = f"{now.strftime('%Y-%m-%d %H:%M:%S')} [INFO] a.b: hi"
        log = tmp_path / "app.log"
        log.write_text(line, encoding="utf-8")
        analyzer = LogAnalyzer(str(log))
        assert analyzer.entries  # load_logs 在构造时执行
        assert analyzer.entries[0].message == "hi"


class TestStatistics:
    def test_empty(self):
        analyzer = LogAnalyzer()
        assert analyzer.get_statistics() == {"total": 0}

    def test_totals_and_level_counts(self):
        analyzer = LogAnalyzer()
        analyzer.entries = [_entry("INFO"), _entry("INFO"), _entry("ERROR")]
        stats = analyzer.get_statistics()
        assert stats["total"] == 3
        assert stats["level_counts"] == {"INFO": 2, "ERROR": 1}
        assert stats["error_count"] == 1

    def test_get_errors_tail(self):
        analyzer = LogAnalyzer()
        analyzer.entries = [_entry("ERROR"), _entry("INFO"), _entry("ERROR", message="m2")]
        errors = analyzer.get_errors()
        assert [e["message"] for e in errors] == ["hello", "m2"]  # 取尾部


class TestRequestStats:
    def test_no_request_entries(self):
        analyzer = LogAnalyzer()
        analyzer.entries = [_entry()]
        assert analyzer.get_request_stats() == {}

    def test_request_statistics(self):
        analyzer = LogAnalyzer()
        analyzer.entries = [
            _entry(extra={"endpoint": "/chat", "status": 200, "duration_ms": 50}),
            _entry(extra={"endpoint": "/chat", "status": 200, "duration_ms": 150}),
            _entry(extra={"endpoint": "/files", "status": 500, "duration_ms": 2000}),
        ]
        stats = analyzer.get_request_stats()
        assert stats["total_requests"] == 3
        assert stats["endpoint_counts"] == {"/chat": 2, "/files": 1}
        assert stats["status_counts"] == {200: 2, 500: 1}
        assert stats["avg_duration_ms"] == round((50 + 150 + 2000) / 3, 2)


class TestSlowRequests:
    def test_filters_by_threshold(self):
        analyzer = LogAnalyzer()
        analyzer.entries = [
            _entry(extra={"duration_ms": 500}),
            _entry(extra={"duration_ms": 1500}),
            _entry(extra={"duration_ms": 999}),  # 无 duration → 不含
        ]
        slow = analyzer.get_slow_requests(threshold_ms=1000)
        assert len(slow) == 1
        assert slow[0]["extra"]["duration_ms"] == 1500


class TestPerformanceAnalyzer:
    def test_response_times_empty(self):
        assert PerformanceAnalyzer().analyze_response_times([]) == {}

    def test_response_times_stats(self):
        stats = PerformanceAnalyzer().analyze_response_times([100, 200, 300])
        assert stats["count"] == 3
        assert stats["min"] == 100 and stats["max"] == 300
        assert stats["mean"] == 200 and stats["median"] == 200
        assert stats["p90"] == 300

    def test_throughput_empty(self):
        assert PerformanceAnalyzer().analyze_throughput([]) == {}

    def test_throughput_windows(self):
        ts = [
            datetime(2026, 9, 8, 10, 0, 0),
            datetime(2026, 9, 8, 10, 0, 30),
            datetime(2026, 9, 8, 10, 1, 0),
        ]
        stats = PerformanceAnalyzer().analyze_throughput(ts)
        assert stats["total_requests"] == 3
        assert stats["max_throughput"] == 2
        assert stats["min_throughput"] == 1
