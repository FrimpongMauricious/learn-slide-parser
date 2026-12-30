"""Memory measurement and a soft limit, so image-heavy files fail cleanly
instead of the container being killed.

RSS is measured for this process plus its child processes (Tesseract runs as
a subprocess and counts toward the container's memory limit too).

- track(): while work runs, a background sampler records the peak RSS. Nested
  calls reuse the outer tracker.
- check(where): logs current/peak RSS at DEBUG and raises FileTooComplex when
  RSS is over MAX_RSS_MB (or the sampler saw it go over since the last check).
"""
import contextvars
import logging
import os
import threading
from contextlib import contextmanager

import psutil

logger = logging.getLogger(__name__)

MAX_RSS_MB = float(os.getenv("MAX_RSS_MB", "420"))
SAMPLE_INTERVAL_SECONDS = 0.05

FILE_TOO_COMPLEX_MESSAGE = "This file has too many large images. Try a smaller part of it."

_process = psutil.Process()


class FileTooComplex(Exception):
    def __init__(self, rss_mb: float):
        super().__init__(FILE_TOO_COMPLEX_MESSAGE)
        self.rss_mb = rss_mb


def rss_mb() -> float:
    """RSS of this process and its children, in MB."""
    total = _process.memory_info().rss
    try:
        children = _process.children(recursive=True)
    except psutil.Error:
        children = []
    for child in children:
        try:
            total += child.memory_info().rss
        except psutil.Error:
            pass  # exited meanwhile
    return total / 2**20


class Tracker:
    def __init__(self):
        self.peak_mb = rss_mb()
        self.over_limit_mb: float | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._sample, name="memory-sampler", daemon=True)

    def record(self, value: float) -> None:
        with self._lock:
            self.peak_mb = max(self.peak_mb, value)
            if value > MAX_RSS_MB and self.over_limit_mb is None:
                self.over_limit_mb = value

    def _sample(self) -> None:
        while not self._stop.wait(SAMPLE_INTERVAL_SECONDS):
            self.record(rss_mb())


_tracker: contextvars.ContextVar[Tracker | None] = contextvars.ContextVar("memory_tracker", default=None)


@contextmanager
def track():
    """Samples peak RSS while the block runs. Yields the Tracker."""
    existing = _tracker.get()
    if existing is not None:
        yield existing
        return
    tracker = Tracker()
    token = _tracker.set(tracker)
    tracker._thread.start()
    try:
        yield tracker
    finally:
        tracker._stop.set()
        tracker._thread.join()
        tracker.record(rss_mb())
        _tracker.reset(token)


def current_peak_mb() -> float | None:
    tracker = _tracker.get()
    return tracker.peak_mb if tracker else None


def check(where: str) -> float:
    """Logs RSS at DEBUG; raises FileTooComplex if it is (or recently was) over MAX_RSS_MB."""
    value = rss_mb()
    tracker = _tracker.get()
    if tracker is not None:
        tracker.record(value)
    peak = tracker.peak_mb if tracker else value
    logger.debug("Memory %s: %.0f MB (peak %.0f MB).", where, value, peak)
    over = value if value > MAX_RSS_MB else (tracker.over_limit_mb if tracker else None)
    if over is not None:
        logger.warning("Memory %s: %.0f MB is over the %.0f MB limit; stopping this file.", where, over, MAX_RSS_MB)
        raise FileTooComplex(over)
    return value
