"""日志分析模块。

提供日志分析功能：
- 日志统计
- 错误分析
- 性能分析
"""

import re
import json
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta
from collections import Counter, defaultdict
from pathlib import Path

from ..core import get_logger

logger = get_logger(__name__)


class LogEntry:
    """日志条目。"""
    
    def __init__(
        self,
        timestamp: datetime,
        level: str,
        logger_name: str,
        message: str,
        extra: Dict[str, Any] = None,
    ):
        self.timestamp = timestamp
        self.level = level
        self.logger_name = logger_name
        self.message = message
        self.extra = extra or {}
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "level": self.level,
            "logger": self.logger_name,
            "message": self.message,
            "extra": self.extra,
        }


class LogAnalyzer:
    """日志分析器。
    
    使用示例：
        analyzer = LogAnalyzer("logs/app.log")
        stats = analyzer.get_statistics()
    """
    
    def __init__(self, log_file: str = None):
        """初始化日志分析器。"""
        self.log_file = log_file
        self.entries: List[LogEntry] = []
        self.logger = get_logger("log_analyzer")
        
        if log_file:
            self.load_logs()
    
    def load_logs(self, hours: int = 24) -> None:
        """加载日志。"""
        if not self.log_file or not Path(self.log_file).exists():
            return
        
        cutoff = datetime.now() - timedelta(hours=hours)
        
        try:
            with open(self.log_file, 'r', encoding='utf-8') as f:
                for line in f:
                    entry = self._parse_line(line)
                    if entry and entry.timestamp >= cutoff:
                        self.entries.append(entry)
        except Exception as e:
            self.logger.error(f"加载日志失败: {e}")
    
    def _parse_line(self, line: str) -> Optional[LogEntry]:
        """解析日志行。"""
        # 简化的日志解析
        pattern = r'(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) \[(\w+)\] (\w+): (.+)'
        match = re.match(pattern, line)
        
        if match:
            timestamp_str, level, name, message = match.groups()
            return LogEntry(
                timestamp=datetime.strptime(timestamp_str, "%Y-%m-%d %H:%M:%S"),
                level=level,
                logger_name=name,
                message=message,
            )
        return None
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息。"""
        if not self.entries:
            return {"total": 0}
        
        # 按级别统计
        level_counts = Counter(e.level for e in self.entries)
        
        # 按小时统计
        hour_counts = Counter(e.timestamp.hour for e in self.entries)
        
        # 错误消息
        errors = [e for e in self.entries if e.level == "ERROR"]
        error_messages = Counter(e.message[:100] for e in errors)
        
        return {
            "total": len(self.entries),
            "level_counts": dict(level_counts),
            "hour_distribution": dict(sorted(hour_counts.items())),
            "error_count": len(errors),
            "top_errors": error_messages.most_common(10),
            "time_range": {
                "start": self.entries[0].timestamp.isoformat(),
                "end": self.entries[-1].timestamp.isoformat(),
            },
        }
    
    def get_errors(self, limit: int = 50) -> List[Dict[str, Any]]:
        """获取错误日志。"""
        errors = [e for e in self.entries if e.level == "ERROR"]
        return [e.to_dict() for e in errors[-limit:]]
    
    def get_slow_requests(self, threshold_ms: float = 1000) -> List[Dict[str, Any]]:
        """获取慢请求。"""
        slow = []
        for entry in self.entries:
            if "duration_ms" in entry.extra:
                if entry.extra["duration_ms"] > threshold_ms:
                    slow.append(entry.to_dict())
        return slow
    
    def get_request_stats(self) -> Dict[str, Any]:
        """获取请求统计。"""
        request_entries = [e for e in self.entries if "endpoint" in e.extra]
        
        if not request_entries:
            return {}
        
        # 按端点统计
        endpoint_counts = Counter(e.extra["endpoint"] for e in request_entries)
        
        # 按状态码统计
        status_counts = Counter(e.extra.get("status", "unknown") for e in request_entries)
        
        # 平均响应时间
        durations = [e.extra.get("duration_ms", 0) for e in request_entries]
        avg_duration = sum(durations) / len(durations) if durations else 0
        
        return {
            "total_requests": len(request_entries),
            "endpoint_counts": dict(endpoint_counts.most_common(20)),
            "status_counts": dict(status_counts),
            "avg_duration_ms": round(avg_duration, 2),
        }


class PerformanceAnalyzer:
    """性能分析器。"""
    
    def __init__(self):
        """初始化性能分析器。"""
        self.logger = get_logger("perf_analyzer")
    
    def analyze_response_times(
        self,
        response_times: List[float],
    ) -> Dict[str, Any]:
        """分析响应时间。"""
        if not response_times:
            return {}
        
        sorted_times = sorted(response_times)
        n = len(sorted_times)
        
        return {
            "count": n,
            "min": round(min(sorted_times), 3),
            "max": round(max(sorted_times), 3),
            "mean": round(sum(sorted_times) / n, 3),
            "median": round(sorted_times[n // 2], 3),
            "p90": round(sorted_times[int(n * 0.9)], 3),
            "p95": round(sorted_times[int(n * 0.95)], 3),
            "p99": round(sorted_times[int(n * 0.99)], 3),
        }
    
    def analyze_throughput(
        self,
        timestamps: List[datetime],
        window_seconds: int = 60,
    ) -> Dict[str, Any]:
        """分析吞吐量。"""
        if not timestamps:
            return {}
        
        # 按时间窗口分组
        windows = defaultdict(int)
        for ts in timestamps:
            window_key = ts.replace(second=0, microsecond=0)
            windows[window_key] += 1
        
        throughputs = list(windows.values())
        
        return {
            "total_requests": len(timestamps),
            "avg_throughput": round(sum(throughputs) / len(throughputs), 2),
            "max_throughput": max(throughputs),
            "min_throughput": min(throughputs),
        }


# 便捷函数
def analyze_logs(log_file: str, hours: int = 24) -> Dict[str, Any]:
    """分析日志。"""
    analyzer = LogAnalyzer(log_file)
    analyzer.load_logs(hours)
    return analyzer.get_statistics()
