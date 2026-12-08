"""Per-stage latency capture; every query response carries timings_ms for the eval."""
from __future__ import annotations

import time
from contextlib import contextmanager


class StageTimer:
    def __init__(self) -> None:
        self._t0 = time.perf_counter()
        self.timings_ms: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.timings_ms[name] = round((time.perf_counter() - start) * 1000, 1)

    def mark(self, name: str) -> None:
        """Record elapsed time since the timer was created (e.g. first_token)."""
        self.timings_ms.setdefault(name, round((time.perf_counter() - self._t0) * 1000, 1))

    def total(self) -> dict[str, float]:
        self.timings_ms["total"] = round((time.perf_counter() - self._t0) * 1000, 1)
        return self.timings_ms
