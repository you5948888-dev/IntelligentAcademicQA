"""检索阶段计时器 StageTimer 的纯逻辑单测。"""

import time

from rag.retrieval.timing import StageTimer


def test_stage_timer_records_marks():
    timer = StageTimer()
    start = timer.stage_start()
    time.sleep(0.001)
    timer.mark_from("retrieve", start)
    result = timer.finalize()

    assert "retrieve" in result
    assert result["retrieve"] >= 0.0
    assert "total" in result
    assert result["total"] >= 0.0


def test_stage_timer_overwrites_and_rounds():
    timer = StageTimer()
    timer.mark_from("a", timer.stage_start())
    timer.mark_from("a", timer.stage_start())  # 覆盖同名阶段，不累计。
    assert list(timer.timings_ms) == ["a"]
    assert isinstance(timer.timings_ms["a"], float)
