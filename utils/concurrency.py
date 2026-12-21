"""Bounded, order-preserving concurrency for Claude calls and OCR."""
import threading
from concurrent.futures import FIRST_EXCEPTION, CancelledError, ThreadPoolExecutor, wait
from typing import Callable, Iterable, TypeVar

# Most Claude API calls (question generation and image descriptions) in
# flight at once, per request. Tune here.
MAX_CONCURRENT_AI_CALLS = 5

# Most Tesseract OCR jobs at once. pytesseract runs Tesseract as a separate
# process, so threads give real parallelism without a process pool.
MAX_OCR_WORKERS = 4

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
        futures = [pool.submit(guarded, item) for item in items]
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
