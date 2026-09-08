"""人工干预（审核队列 + HumanInTheLoop）的确定性单测。

异步部分用 asyncio.run 驱动，避免依赖 pytest-asyncio。
"""

import asyncio
from datetime import datetime

from app.human_in_loop import (
    HumanInTheLoop,
    ReviewQueue,
    ReviewRequest,
    ReviewStatus,
    get_human_in_loop,
)


class TestReviewStatus:
    def test_values(self):
        assert ReviewStatus.PENDING.value == "pending"
        assert ReviewStatus.MODIFIED.value == "modified"
        assert ReviewStatus.TIMEOUT.value == "timeout"


class TestReviewRequest:
    def test_to_dict_defaults(self):
        d = ReviewRequest(id="r1", query="q", answer="a").to_dict()
        assert d["status"] == "pending"
        assert d["reviewer"] is None
        assert d["has_modified"] is False
        assert d["reviewed_at"] is None

    def test_to_dict_truncates_long_answer(self):
        long_ans = "x" * 300
        d = ReviewRequest(id="r1", query="q", answer=long_ans).to_dict()
        assert d["answer"].endswith("...")

    def test_to_dict_has_modified_flag(self):
        req = ReviewRequest(id="r1", query="q", answer="a")
        req.modified_answer = "new"
        assert req.to_dict()["has_modified"] is True

    def test_to_dict_reviewed_at(self):
        req = ReviewRequest(id="r1", query="q", answer="a")
        req.reviewed_at = datetime.now()
        assert req.to_dict()["reviewed_at"] is not None


def _req(r_id, status=ReviewStatus.PENDING):
    return ReviewRequest(id=r_id, query=f"q-{r_id}", answer="ans")


class TestReviewQueue:
    def test_add_and_get_pending(self):
        q = ReviewQueue()
        q.add(_req("1"))
        q.add(_req("2"))
        assert len(q.get_pending()) == 2
        assert len(q.get_pending(limit=1)) == 1

    def test_get_pending_excludes_completed(self):
        q = ReviewQueue()
        q.add(_req("1"))
        q.approve("1", "reviewer")
        assert q.get_pending() == []

    def test_get_pending_excludes_rejected(self):
        q = ReviewQueue()
        q.add(_req("1"))
        q.reject("1", "reviewer")
        assert q.get_pending() == []

    def test_get_by_id_in_queue_and_completed(self):
        q = ReviewQueue()
        q.add(_req("1"))
        assert q.get_by_id("1").id == "1"
        q.approve("1", "reviewer")
        assert q.get_by_id("1").status is ReviewStatus.APPROVED

    def test_get_by_id_unknown(self):
        assert ReviewQueue().get_by_id("nope") is None

    def test_approve(self):
        q = ReviewQueue()
        q.add(_req("1"))
        assert q.approve("1", "alice", "ok") is True
        item = q.completed["1"]
        assert item.status is ReviewStatus.APPROVED
        assert item.reviewer == "alice"
        assert item.review_comment == "ok"
        assert item.reviewed_at is not None
        assert len(q.queue) == 0

    def test_reject(self):
        q = ReviewQueue()
        q.add(_req("1"))
        q.reject("1", "bob", "no")
        assert q.completed["1"].status is ReviewStatus.REJECTED
        assert q.completed["1"].reviewer == "bob"

    def test_modify(self):
        q = ReviewQueue()
        q.add(_req("1"))
        q.modify("1", "carol", "revised")
        item = q.completed["1"]
        assert item.status is ReviewStatus.MODIFIED
        assert item.modified_answer == "revised"

    def test_mutate_unknown_returns_false(self):
        q = ReviewQueue()
        assert q.approve("x", "alice") is False
        assert q.reject("x", "alice") is False
        assert q.modify("x", "alice", "m") is False

    def test_statistics(self):
        q = ReviewQueue()
        q.add(_req("1"))
        q.add(_req("2"))
        q.add(_req("3"))
        q.approve("1", "a")
        q.reject("2", "b")
        q.modify("3", "c", "m")
        stats = q.get_statistics()
        assert stats["approved"] == 1
        assert stats["rejected"] == 1
        assert stats["modified"] == 1
        assert stats["pending"] == 0
        assert stats["total"] == 3

    def test_maxlen_eviction(self):
        q = ReviewQueue(max_size=2)
        q.add(_req("1"))
        q.add(_req("2"))
        q.add(_req("3"))  # 最旧被弹出
        assert len(q.queue) == 2
        assert q.get_by_id("1") is None


class TestHumanInTheLoop:
    def test_sync_approve_and_stats(self):
        hitl = HumanInTheLoop()
        hitl.review_queue.add(_req("1"))
        assert hitl.approve("1", "admin") is True
        assert hitl.get_statistics()["approved"] == 1
        assert hitl.get_pending_reviews() == []
        assert hitl.reject("missing", "admin") is False

    def test_sync_modify(self):
        hitl = HumanInTheLoop()
        hitl.review_queue.add(_req("1"))
        hitl.modify("1", "admin", "fixed")
        assert hitl.get_statistics()["modified"] == 1

    def test_wait_timeout_auto_approves(self):
        async def scenario():
            hitl = HumanInTheLoop()
            rid = await hitl.submit_for_review("q", "a")
            # 无人审核 → 极短超时后自动批准
            return await hitl.wait_for_review(rid, timeout=0.001)

        result = asyncio.run(scenario())
        assert result.status is ReviewStatus.APPROVED
        assert result.reviewer == "system"

    def test_wait_unknown_returns_timeout(self):
        async def scenario():
            hitl = HumanInTheLoop()
            return await hitl.wait_for_review("nope", timeout=60)

        result = asyncio.run(scenario())
        assert result.status is ReviewStatus.TIMEOUT

    def test_wait_returns_when_approved(self):
        async def scenario():
            hitl = HumanInTheLoop()
            rid = await hitl.submit_for_review("q", "a")

            async def do_approve():
                await asyncio.sleep(0.01)
                hitl.approve(rid, "admin", "looks good")

            task = asyncio.create_task(do_approve())
            result = await hitl.wait_for_review(rid, timeout=5)
            await task
            return result

        result = asyncio.run(scenario())
        assert result.status is ReviewStatus.APPROVED
        assert result.reviewer == "admin"
        assert result.review_comment == "looks good"

    def test_notify_review_complete_sets_event(self):
        async def scenario():
            hitl = HumanInTheLoop()
            rid = await hitl.submit_for_review("q", "a")
            hitl.notify_review_complete(rid)
            result = await hitl.wait_for_review(rid, timeout=5)
            return result.status

        assert asyncio.run(scenario()) is ReviewStatus.PENDING  # 事件已置位，未走审核，直接返回

    def test_submit_for_review_creates_event(self):
        async def scenario():
            hitl = HumanInTheLoop()
            rid = await hitl.submit_for_review("q", "a")
            return rid in hitl.waiting_events

        assert asyncio.run(scenario()) is True


def test_singleton():
    a = get_human_in_loop()
    b = get_human_in_loop()
    assert a is b
