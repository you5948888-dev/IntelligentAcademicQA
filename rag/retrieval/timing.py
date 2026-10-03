import time


class StageTimer:
    def __init__(self) -> None:
        self._start = time.perf_counter()
        self.timings_ms: dict[str, float] = {}

    def mark_from(self, stage: str, stage_start: float) -> None:
        self.timings_ms[stage] = round((time.perf_counter() - stage_start) * 1000, 2)

    def stage_start(self) -> float:
        return time.perf_counter()

    def finalize(self) -> dict[str, float]:
        self.timings_ms["total"] = round((time.perf_counter() - self._start) * 1000, 2)
        return self.timings_ms
