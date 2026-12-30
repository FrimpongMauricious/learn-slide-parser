"""Bounded, order-preserving concurrency for Claude calls and OCR."""
import contextvars
import os
import threading
from concurrent.futures import FIRST_EXCEPTION, CancelledError, ThreadPoolExecutor, wait
from contextlib import contextmanager
from typing import Callable, Iterable, TypeVar

from utils import jobs

# Most Claude API calls (question generation, image descriptions, option
# repair) in flight at once, across the whole process: sync requests and
# background jobs share these slots. Tune here.
MAX_CONCURRENT_AI_CALLS = 5

# Most Tesseract OCR jobs at once, process-wide (OCR_CONCURRENCY). pytesseract
# runs Tesseract as a separate process, so threads give real parallelism; each
# one also costs memory (its image plus the Tesseract process), so the default
# is low enough for a 512 MB instance.
MAX_OCR_WORKERS = max(1, int(os.getenv("OCR_CONCURRENCY", "2")))

# Images held in memory for vision at once, per file (VISION_CONCURRENCY).
# Vision calls also take AI slots.
VISION_CONCURRENCY = max(1, int(os.getenv("VISION_CONCURRENCY", "2")))

_ai_slots = threading.BoundedSemaphore(MAX_CONCURRENT_AI_CALLS)
_ocr_slots = threading.BoundedSemaphore(MAX_OCR_WORKERS)


@contextmanager
def _slot(semaphore: threading.BoundedSemaphore):
    # A cancelled job starts no new call: check before waiting for a slot
    # and again once one is free.
    jobs.check_cancelled()
    with semaphore:
        jobs.check_cancelled()
        yield


def ai_slot():
    """Hold one of the process-wide Claude call slots for the duration of a call."""
    return _slot(_ai_slots)


def ocr_slot():
    """Hold one of the process-wide Tesseract slots for the duration of an OCR run."""
    return _slot(_ocr_slots)

T = TypeVar("T")
R = TypeVar("R")


def run_in_order(fn: Callable[[T], R], items: Iterable[T], max_workers: int) -> list[R]:
    """Run fn on every item with at most max_workers at once.

    Returns the results in input order, whatever order they finish in. If any
    call raises, calls that haven't started are cancelled and the exception
    is re-raised immediately, without waiting for calls still in flight
    (their results are discarded).
    """
    items = list(items)
    if not items:
        return []

    # Set by the worker whose call fails, before that worker can pick up the
    # next item, so no new call starts after a failure.
    aborted = threading.Event()

    def guarded(item):
        if aborted.is_set():
            raise CancelledError()
        try:
            return fn(item)
        except BaseException:
            aborted.set()
            raise

    pool = ThreadPoolExecutor(max_workers=min(max_workers, len(items)))
    try:
        # Each worker runs in a copy of the caller's context, so job progress
        # and cancellation (utils.jobs) follow the work into the pool.
        futures = [pool.submit(contextvars.copy_context().run, guarded, item) for item in items]
        pending = set(futures)
        while pending:
            _, pending = wait(pending, return_when=FIRST_EXCEPTION)
            # Raise the real error (not a CancelledError from a skipped item)
            # as soon as it is recorded; keep waiting only until then.
            for future in futures:
                if future.done() and not future.cancelled():
                    error = future.exception()
                    if error is not None and not isinstance(error, CancelledError):
                        raise error
        return [future.result() for future in futures]
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
