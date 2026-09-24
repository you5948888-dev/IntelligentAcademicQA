"""scheduler/__init__.py 任务调度器（添加/移除/执行/状态转换，确定性）单测。"""

import app.scheduler as scheduler_mod
from app.scheduler import (
    ScheduledTask,
    TaskScheduler,
    TaskStatus,
    get_scheduler,
    start_scheduler,
    stop_scheduler,
)


class TestTaskStatus:
    def test_enum_values(self):
        assert TaskStatus.PENDING == "pending"
        assert TaskStatus.COMPLETED == "completed"
        assert TaskStatus.FAILED == "failed"
        assert TaskStatus.CANCELLED == "cancelled"


class TestAddRemove:
    def test_add_task_returns_id(self):
        s = TaskScheduler()
        tid = s.add_task("backup", lambda: None, interval_seconds=60)
        assert tid.startswith("task_")
        assert len(s.tasks) == 1

    def test_add_run_immediately_sets_next_run_now(self):
        s = TaskScheduler()
        tid = s.add_task("cleanup", lambda: None, interval_seconds=60, run_immediately=True)
        assert s.tasks[tid].next_run is not None

    def test_remove_task(self):
        s = TaskScheduler()
        tid = s.add_task("t", lambda: None, 60)
        assert s.remove_task(tid) is True
        assert s.remove_task("missing") is False
        assert len(s.tasks) == 0


class TestExecuteTask:
    def test_success_updates_status_and_count(self):
        s = TaskScheduler()
        calls = []

        def job():
            calls.append(1)

        tid = s.add_task("job", job, 60)
        task = s.tasks[tid]
        s._execute_task(task)
        assert task.status == TaskStatus.COMPLETED
        assert task.run_count == 1
        assert task.last_run is not None
        assert calls == [1]

    def test_failure_sets_failed_and_error(self):
        s = TaskScheduler()
        tid = s.add_task("boom", lambda: (_ for _ in ()).throw(RuntimeError("x")), 60)
        task = s.tasks[tid]
        s._execute_task(task)
        assert task.status == TaskStatus.FAILED
        assert "x" in (task.error or "")

    def test_next_run_scheduled_after_execution(self, monkeypatch):
        from datetime import datetime as real_dt
        from datetime import timedelta

        class FakeDT:
            current = real_dt(2026, 1, 1, 0, 0, 0)

            @classmethod
            def now(cls):
                return cls.current

        monkeypatch.setattr(scheduler_mod, "datetime", FakeDT)
        s = TaskScheduler()
        tid = s.add_task("t", lambda: None, 60)
        task = s.tasks[tid]
        before = task.next_run
        FakeDT.current += timedelta(seconds=5)
        s._execute_task(task)
        # 执行后 next_run = 执行时刻 + interval = (add时刻+5s) + 60s = before + 5s
        assert task.next_run == before + timedelta(seconds=5)


class TestStartStop:
    def test_start_then_stop(self):
        s = TaskScheduler()
        s.start()
        assert s.running is True
        assert s.thread is not None
        s.stop()
        assert s.running is False

    def test_start_is_idempotent(self):
        s = TaskScheduler()
        s.start()
        thread = s.thread
        s.start()  # 已运行则直接返回
        assert s.thread is thread
        s.stop()


class TestGetTasks:
    def test_get_tasks_serializes(self):
        s = TaskScheduler()
        tid = s.add_task("t", lambda: None, 60)
        s.tasks[tid].run_count = 3
        s.tasks[tid].status = TaskStatus.COMPLETED
        items = s.get_tasks()
        assert len(items) == 1
        assert items[0]["name"] == "t"
        assert items[0]["status"] == "completed"
        assert items[0]["run_count"] == 3


class TestSchedulerSingleton:
    def test_get_scheduler_singleton(self, monkeypatch):
        monkeypatch.setattr(scheduler_mod, "_scheduler", None)
        a = get_scheduler()
        b = get_scheduler()
        assert a is b

    def test_start_stop_helpers(self, monkeypatch):
        monkeypatch.setattr(scheduler_mod, "_scheduler", None)
        s = get_scheduler()
        start_scheduler()
        assert s.running is True
        stop_scheduler()
        assert s.running is False


class TestScheduledTask:
    def test_dataclass_defaults(self):
        t = ScheduledTask(id="1", name="n", func=lambda: None, interval_seconds=10)
        assert t.status == TaskStatus.PENDING
        assert t.last_run is None
        assert t.next_run is None
        assert t.error is None
        assert t.run_count == 0
