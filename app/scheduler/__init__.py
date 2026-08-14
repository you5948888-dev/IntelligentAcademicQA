"""任务调度模块。

提供定时任务功能：
- 定时备份
- 定时清理
- 定时统计
"""

import time
import threading
from typing import Callable, Dict, Any, Optional, List
from datetime import datetime, timedelta
from dataclasses import dataclass
from enum import Enum

from ..core import get_logger

logger = get_logger(__name__)


class TaskStatus(str, Enum):
    """任务状态。"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class ScheduledTask:
    """定时任务。"""
    id: str
    name: str
    func: Callable
    interval_seconds: int
    status: TaskStatus = TaskStatus.PENDING
    last_run: Optional[datetime] = None
    next_run: Optional[datetime] = None
    error: Optional[str] = None
    run_count: int = 0


class TaskScheduler:
    """任务调度器。"""
    
    def __init__(self):
        self.tasks: Dict[str, ScheduledTask] = {}
        self.running = False
        self.thread: Optional[threading.Thread] = None
        self.logger = get_logger("scheduler")
    
    def add_task(
        self,
        name: str,
        func: Callable,
        interval_seconds: int,
        run_immediately: bool = False,
    ) -> str:
        """添加定时任务。"""
        import uuid
        task_id = f"task_{uuid.uuid4().hex[:8]}"
        
        next_run = datetime.now() if run_immediately else datetime.now() + timedelta(seconds=interval_seconds)
        
        self.tasks[task_id] = ScheduledTask(
            id=task_id,
            name=name,
            func=func,
            interval_seconds=interval_seconds,
            next_run=next_run,
        )
        
        self.logger.info(f"添加定时任务: {name}")
        return task_id
    
    def remove_task(self, task_id: str) -> bool:
        """移除任务。"""
        if task_id in self.tasks:
            del self.tasks[task_id]
            return True
        return False
    
    def start(self) -> None:
        """启动调度器。"""
        if self.running:
            return
        
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        self.logger.info("任务调度器启动")
    
    def stop(self) -> None:
        """停止调度器。"""
        self.running = False
        if self.thread:
            self.thread.join(timeout=5)
        self.logger.info("任务调度器停止")
    
    def _run(self) -> None:
        """运行调度循环。"""
        while self.running:
            now = datetime.now()
            
            for task_id, task in self.tasks.items():
                if task.status == TaskStatus.CANCELLED:
                    continue
                
                if task.next_run and now >= task.next_run:
                    self._execute_task(task)
            
            time.sleep(1)
    
    def _execute_task(self, task: ScheduledTask) -> None:
        """执行任务。"""
        self.logger.info(f"执行任务: {task.name}")
        
        task.status = TaskStatus.RUNNING
        task.last_run = datetime.now()
        
        try:
            task.func()
            task.status = TaskStatus.COMPLETED
            task.run_count += 1
        except Exception as e:
            task.status = TaskStatus.FAILED
            task.error = str(e)
            self.logger.error(f"任务失败: {task.name}, 错误: {e}")
        
        task.next_run = datetime.now() + timedelta(seconds=task.interval_seconds)
    
    def get_tasks(self) -> List[Dict[str, Any]]:
        """获取所有任务。"""
        return [
            {
                "id": task.id,
                "name": task.name,
                "status": task.status.value,
                "interval_seconds": task.interval_seconds,
                "last_run": task.last_run.isoformat() if task.last_run else None,
                "next_run": task.next_run.isoformat() if task.next_run else None,
                "run_count": task.run_count,
                "error": task.error,
            }
            for task in self.tasks.values()
        ]


_scheduler: Optional[TaskScheduler] = None


def get_scheduler() -> TaskScheduler:
    """获取调度器实例。"""
    global _scheduler
    if _scheduler is None:
        _scheduler = TaskScheduler()
    return _scheduler


def start_scheduler() -> None:
    """启动调度器。"""
    get_scheduler().start()


def stop_scheduler() -> None:
    """停止调度器。"""
    get_scheduler().stop()
