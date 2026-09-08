"""企业级消息队列的确定性单测（用 object.__new__ 隔离全局单例）。"""

from app.enterprise.message_queue import (
    Message,
    MessageQueue,
    MessageType,
    publish_event,
    publish_task,
)


def fresh():
    mq = object.__new__(MessageQueue)
    mq.__init__()
    return mq


def _submodule():
    # enterprise/__init__ 用单例遮蔽了子模块名，须经 importlib 取到真实子模块以覆写其全局。
    import importlib

    return importlib.import_module("app.enterprise.message_queue")


class TestMessage:
    def test_to_dict_roundtrip(self):
        m = Message(id="m1", type=MessageType.TASK, topic="t", payload={"a": 1})
        d = m.to_dict()
        assert d["type"] == "task"
        assert d["timestamp"] is not None  # 默认补时间戳
        assert d["retry_count"] == 0

    def test_json_roundtrip(self):
        m = Message(
            id="m1", type=MessageType.EVENT, topic="kb", payload={"x": [1, 2]}, retry_count=2
        )
        restored = Message.from_json(m.to_json())
        assert restored.id == "m1"
        assert restored.type is MessageType.EVENT
        assert restored.topic == "kb"
        assert restored.payload == {"x": [1, 2]}
        assert restored.retry_count == 2
        assert restored.timestamp == m.timestamp


class TestMessageQueue:
    def test_publish_creates_queue_and_stats(self):
        mq = fresh()
        _id = mq.publish("chat", {"q": "hi"})
        assert "chat" in mq.queues
        assert mq.stats["published"] == 1
        assert mq.get_stats()["queue_sizes"]["chat"] == 1
        assert isinstance(_id, str) and _id

    def test_topics_isolated(self):
        mq = fresh()
        mq.publish("a", {})
        mq.publish("b", {})
        assert set(mq.queues) == {"a", "b"}
        assert mq.queues["a"].qsize() == 1 and mq.queues["b"].qsize() == 1

    def test_subscribe_count(self):
        mq = fresh()
        mq.subscribe("t", lambda m: None)
        mq.subscribe("t", lambda m: None)
        assert mq.get_stats()["subscriber_count"] == 2

    def test_process_no_handler_noop(self):
        mq = fresh()
        mq.publish("no-sub", {"v": 1})
        mq._process_message("no-sub", mq.queues["no-sub"].get())
        assert mq.stats["consumed"] == 0 and mq.stats["failed"] == 0

    def test_process_success(self):
        mq = fresh()
        calls = []
        mq.subscribe("t", lambda m: calls.append(m.payload))
        msg = Message(id="1", type=MessageType.EVENT, topic="t", payload={"v": 2})
        mq.publish("t", {"v": 2})
        mq._process_message("t", msg)
        assert calls == [{"v": 2}]
        assert mq.stats["consumed"] == 1

    def test_process_retry_requeues(self):
        from queue import Queue

        mq = fresh()
        mq.queues["t"] = Queue()
        mq.subscribe("t", lambda m: (_ for _ in ()).throw(RuntimeError("fail")))
        msg = Message(
            id="1", type=MessageType.TASK, topic="t", payload={}, retry_count=0, max_retries=3
        )
        mq._process_message("t", msg)
        assert mq.stats["failed"] == 1
        assert mq.stats["retried"] == 1
        assert msg.retry_count == 1
        assert mq.queues["t"].qsize() == 1  # 已重新入队

    def test_process_retries_exhausted_no_requeue(self):
        from queue import Queue

        mq = fresh()
        mq.queues["t"] = Queue()
        mq.subscribe("t", lambda m: (_ for _ in ()).throw(RuntimeError("fail")))
        msg = Message(
            id="1", type=MessageType.TASK, topic="t", payload={}, retry_count=3, max_retries=3
        )
        mq._process_message("t", msg)
        assert mq.stats["failed"] == 1
        assert mq.stats["retried"] == 0  # 已达上限，不再重试
        assert mq.queues["t"].qsize() == 0

    def test_health_check_stopped(self):
        mq = fresh()
        check = mq.health_check()
        assert check["status"] == "stopped"
        assert check["stats"]["published"] == 0


class TestConvenience:
    def test_publish_task_uses_task_type(self):
        mq = fresh()
        _submodule().message_queue = mq  # 让便捷函数落到隔离实例
        publish_task("build", {"job": 1})
        assert mq.queues["build"].get().type is MessageType.TASK

    def test_publish_event_uses_event_type(self):
        mq = fresh()
        _submodule().message_queue = mq
        publish_event("notify", {})
        assert mq.queues["notify"].get().type is MessageType.EVENT
