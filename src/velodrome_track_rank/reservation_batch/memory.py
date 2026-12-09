"""Small tracemalloc-backed peak-memory meter for the bounded batch executor."""

from __future__ import annotations

import resource
import tracemalloc
from contextlib import contextmanager
from typing import Any, Callable, Iterator, TypeVar

T = TypeVar("T")


class MemoryMeter:
    """Record per-phase Python allocation high-water marks.

    Intervals reset the tracemalloc peak statistic at their boundary so each order's
    processing footprint can be compared against the largest single-order probe.
    """

    def __init__(self) -> None:
        self._owned_tracing = False
        self.interval_peaks: dict[str, int] = {}
        self.interval_current: dict[str, int] = {}
        self.interval_peak_delta: dict[str, int] = {}

    def start(self) -> "MemoryMeter":
        if not tracemalloc.is_tracing():
            tracemalloc.start(25)
            self._owned_tracing = True
        return self

    def stop(self) -> None:
        if self._owned_tracing and tracemalloc.is_tracing():
            tracemalloc.stop()
            self._owned_tracing = False

    @contextmanager
    def interval(self, key: str) -> Iterator[None]:
        if not tracemalloc.is_tracing():
            tracemalloc.start(25)
            self._owned_tracing = True
        tracemalloc.reset_peak()
        start_current, _ = tracemalloc.get_traced_memory()
        try:
            yield
        finally:
            current, peak = tracemalloc.get_traced_memory()
            self.interval_current[key] = int(current)
            self.interval_peaks[key] = int(peak)
            # Incremental high-water above the live state at interval start.  This keeps
            # per-order compute footprints comparable even when earlier order results are
            # retained in the report accumulator.
            self.interval_peak_delta[key] = max(0, int(peak) - int(start_current))

    @staticmethod
    def rss_max_kb() -> int | None:
        """Return process peak resident set size in KiB (Linux ru_maxrss)."""
        try:
            return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        except (AttributeError, ValueError, OSError):
            return None

    @classmethod
    def measure(cls, fn: Callable[[], T]) -> tuple[T, int]:
        """Run ``fn`` once and return ``(result, peak_traced_bytes)``."""
        meter = cls().start()
        try:
            with meter.interval("one_shot"):
                result = fn()
            return result, meter.interval_peaks["one_shot"]
        finally:
            meter.stop()


def ratio_within_limit(batch_peak_bytes: int, baseline_peak_bytes: int, limit_ratio: float = 2.0) -> tuple[float | None, bool | None]:
    """Compute batch/per-order peak ratio and the two-times SLO verdict."""
    if baseline_peak_bytes <= 0:
        return None, None
    ratio = batch_peak_bytes / baseline_peak_bytes
    return ratio, ratio <= limit_ratio + 1e-9
