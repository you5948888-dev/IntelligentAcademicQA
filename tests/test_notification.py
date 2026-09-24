"""app/notification/__init__.py 通知模块确定性单测。"""

import httpx

from app.notification import (
    BaseNotifier,
    DingTalkNotifier,
    Notification,
    NotificationManager,
    WebhookNotifier,
    get_notification_manager,
)


class FakeResponse:
    def __init__(self, status_code):
        self.status_code = status_code


class TestNotification:
    def test_default_metadata(self):
        n = Notification(title="t", content="c")
        assert n.metadata == {}
        assert n.level == "info"

    def test_provided_values(self):
        n = Notification(title="t", content="c", level="error", metadata={"x": 1})
        assert n.level == "error"
        assert n.metadata == {"x": 1}


class TestWebhookNotifier:
    def test_success(self, monkeypatch):
        calls = {}

        def fake_post(url, json=None, timeout=None):
            calls["url"] = url
            calls["json"] = json
            return FakeResponse(200)

        monkeypatch.setattr(httpx, "post", fake_post)
        notifier = WebhookNotifier("https://example.com/hook")
        ok = notifier.send(Notification(title="标题", content="内容", level="warning"))
        assert ok is True
        assert calls["url"] == "https://example.com/hook"
        assert calls["json"]["level"] == "warning"

    def test_non_200_returns_false(self, monkeypatch):
        monkeypatch.setattr(httpx, "post", lambda *a, **k: FakeResponse(500))
        assert WebhookNotifier("https://x").send(Notification("t", "c")) is False

    def test_exception_returns_false(self, monkeypatch):
        def boom(*a, **k):
            raise ConnectionError("network down")

        monkeypatch.setattr(httpx, "post", boom)
        assert WebhookNotifier("https://x").send(Notification("t", "c")) is False


class TestDingTalkNotifier:
    def test_payload_format(self, monkeypatch):
        calls = {}

        def fake_post(url, json=None, timeout=None):
            calls["json"] = json
            return FakeResponse(200)

        monkeypatch.setattr(httpx, "post", fake_post)
        ok = DingTalkNotifier("https://oapi.dingtalk.com/hook").send(
            Notification(title="标题", content="正文")
        )
        assert ok is True
        assert calls["json"]["msgtype"] == "markdown"
        assert "标题" in calls["json"]["markdown"]["text"]

    def test_exception_returns_false(self, monkeypatch):
        def boom(*a, **k):
            raise TimeoutError("timeout")

        monkeypatch.setattr(httpx, "post", boom)
        assert DingTalkNotifier("https://x").send(Notification("t", "c")) is False


class TestNotificationManager:
    def test_add_and_send(self, monkeypatch):
        manager = NotificationManager()

        class FakeNotifier(BaseNotifier):
            def __init__(self, result=True):
                self.result = result
                self.calls = 0

            def send(self, notification):
                self.calls += 1
                return self.result

        ok_notifier = FakeNotifier(True)
        bad_notifier = FakeNotifier(False)
        manager.add_notifier("ok", ok_notifier)
        manager.add_notifier("bad", bad_notifier)

        assert manager.send("ok", Notification("t", "c")) is True
        assert manager.send("bad", Notification("t", "c")) is False
        assert manager.send("missing", Notification("t", "c")) is False

        results = manager.send_all(Notification("t", "c"))
        assert results == {"ok": True, "bad": False}
        assert ok_notifier.calls == 2


class TestGetNotificationManager:
    def test_singleton(self):
        assert get_notification_manager() is get_notification_manager()
        assert isinstance(get_notification_manager(), NotificationManager)
