"""Background jobs with live progress for /parse/jobs and /generate-questions/jobs.

Jobs live in memory (one worker, one instance): a restart loses them, and
GET /jobs/{id} then returns 404. Finished jobs are deleted JOB_TTL_SECONDS
after they end. Each user may have MAX_RUNNING_JOBS_PER_USER running at once.

Work code reports progress through the module-level functions (set_stage,
add_total, advance, set_questions, check_cancelled). They act on the job of
the current thread's context (a ContextVar that run_in_order copies into its
worker threads) and do nothing outside a job, so the sync endpoints run the
same code unchanged.

Progress is one counter per job: `current` only ever increases and `total`
only ever grows (it grows once when a later stage adds its work, e.g. the
top-up round or the images of a document). `detail` holds the named counts
behind it for the app's text: pages/slides/paragraphs and images for parse,
sections and questions for generate.

A job running longer than MAX_RUNTIME_SECONDS fails with JOB_TIMEOUT: its
slot is freed and any work still running is discarded, as with cancel.
"""
import contextvars
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

from utils import memory

logger = logging.getLogger(__name__)

JOB_TTL_SECONDS = 15 * 60
MAX_RUNNING_JOBS_PER_USER = 2
MAX_RUNTIME_SECONDS = 10 * 60
JOB_TIMEOUT_ERROR = {"code": "JOB_TIMEOUT", "message": "This took too long. Please try again."}

RUNNING, DONE, FAILED, CANCELLED = "running", "done", "failed", "cancelled"


class JobCancelled(BaseException):
    """Raised in a job's thread when it has been cancelled.

    A BaseException (like KeyboardInterrupt) so that `except Exception`
    handlers in the work code can't swallow it.
    """


class JobFailed(Exception):
    """A job failure with a client-facing code, e.g. AI_UNAVAILABLE."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


class TooManyJobs(Exception):
    pass


def _iso(moment: datetime) -> str:
    return moment.isoformat(timespec="milliseconds").replace("+00:00", "Z")


@dataclass
class Job:
    id: str
    user_id: str
    kind: str  # "parse" or "generate"
    started_mono: float
    started_at: datetime
    updated_at: datetime
    status: str = RUNNING
    stage: str = "starting"
    current: int = 0
    total: int = 0
    questions_so_far: int | None = None
    result: Any = None
    error: dict | None = None
    finished_mono: float | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    detail: dict = field(default_factory=dict)
    images_prescanned: bool = False  # detail.images_total came from the pre-scan


def _initial_detail(kind: str) -> dict:
    if kind == "parse":
        return {"unit": "page", "pages_done": 0, "pages_total": 0, "images_done": 0, "images_total": 0}
    return {"sections_done": 0, "sections_total": 0, "questions_kept": 0, "target": None}


class JobStore:
    def __init__(self, clock: Callable[[], float] = time.monotonic,
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)):
        self.clock, self.now = clock, now
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    # --- bookkeeping (call with the lock held) ---

    def _time_out(self, job: Job) -> bool:
        """Fails a running job that has run too long (call with the lock held)."""
        if job.status != RUNNING or self.clock() - job.started_mono < MAX_RUNTIME_SECONDS:
            return False
        job.cancel_event.set()  # its thread starts no new AI/OCR call
        job.status, job.error = FAILED, dict(JOB_TIMEOUT_ERROR)
        job.finished_mono = self.clock()
        self._touch(job)
        logger.info("Job %s failed in %.1fs at stage %s (JOB_TIMEOUT).", job.id, self._elapsed(job), job.stage)
        return True

    def enforce_timeout(self, job: Job) -> None:
        with self._lock:
            self._time_out(job)

    def _purge(self) -> None:
        for job in list(self._jobs.values()):
            self._time_out(job)
        now = self.clock()
        for job_id in [j.id for j in self._jobs.values()
                       if j.finished_mono is not None and now - j.finished_mono >= JOB_TTL_SECONDS]:
            del self._jobs[job_id]

    def _touch(self, job: Job) -> None:
        job.updated_at = self.now()

    def _elapsed(self, job: Job) -> float:
        return self.clock() - job.started_mono

    # --- API used by the endpoints ---

    def create(self, user_id: str, kind: str) -> Job:
        with self._lock:
            self._purge()
            running = sum(1 for j in self._jobs.values() if j.user_id == user_id and j.status == RUNNING)
            if running >= MAX_RUNNING_JOBS_PER_USER:
                raise TooManyJobs()
            moment = self.now()
            job = Job(id=uuid.uuid4().hex, user_id=user_id, kind=kind,
                      started_mono=self.clock(), started_at=moment, updated_at=moment,
                      stage="reading" if kind == "parse" else "writing",
                      questions_so_far=0 if kind == "generate" else None,
                      detail=_initial_detail(kind))
            self._jobs[job.id] = job
        return job

    def discard(self, job: Job) -> None:
        """Removes a job that never started (e.g. its request was rate-limited)."""
        with self._lock:
            self._jobs.pop(job.id, None)

    def get(self, user_id: str, job_id: str) -> Job | None:
        """The job if it exists and belongs to this user; None otherwise (-> 404)."""
        with self._lock:
            self._purge()
            job = self._jobs.get(job_id)
            return job if job is not None and job.user_id == user_id else None

    def snapshot(self, job: Job) -> dict:
        with self._lock:
            self._time_out(job)
            body = {
                "job_id": job.id,
                "status": job.status,
                "stage": job.stage,
                "progress": {"current": job.current, "total": job.total} if job.total else None,
                "detail": dict(job.detail),
                "questions_so_far": job.questions_so_far,
                "started_at": _iso(job.started_at),
                "updated_at": _iso(job.updated_at),
            }
            if job.status == DONE:
                body["result"] = job.result
            if job.status == FAILED:
                body["error"] = job.error
            return body

    def cancel(self, job: Job) -> None:
        """Stops new AI/OCR calls for the job; calls already running may finish."""
        with self._lock:
            if job.status != RUNNING:
                return
            job.cancel_event.set()
            job.status, job.finished_mono = CANCELLED, self.clock()
            self._touch(job)
            elapsed = self._elapsed(job)
        logger.info("Job %s cancelled by user %s at stage %s after %.1fs.", job.id, job.user_id, job.stage, elapsed)

    # --- updates from the job's thread ---

    def _update(self, job: Job, change: Callable[[Job], bool]) -> None:
        with self._lock:
            if job.status == RUNNING and change(job):
                self._touch(job)

    def finish(self, job: Job, status: str, result: Any = None, error: dict | None = None,
               peak_mb: float | None = None) -> None:
        with self._lock:
            if job.status != RUNNING:  # cancelled meanwhile: keep that
                return
            job.status, job.result, job.error = status, result, error
            job.finished_mono = self.clock()
            if status == DONE and job.total:
                job.current = job.total
            self._touch(job)
            elapsed = self._elapsed(job)
        memory_note = f", peak memory {peak_mb:.0f} MB" if peak_mb is not None else ""
        if error:
            logger.info("Job %s %s in %.1fs at stage %s (%s%s).", job.id, status, elapsed, job.stage,
                        error["code"], memory_note)
        else:
            logger.info("Job %s %s in %.1fs%s.", job.id, status, elapsed, memory_note)


store = JobStore()

_current: contextvars.ContextVar[Job | None] = contextvars.ContextVar("current_job", default=None)


def run(job: Job, work: Callable[[], Any], on_exit: Callable[[], None] | None = None) -> threading.Thread:
    """Runs work() in a background thread as `job`; its return value becomes the result."""

    def execute():
        try:
            return DONE, work(), None
        except JobCancelled:
            return CANCELLED, None, None
        except JobFailed as exc:
            return FAILED, None, {"code": exc.code, "message": exc.message}
        except Exception:
            logger.exception("Job %s: unexpected error.", job.id)
            return FAILED, None, {"code": "INTERNAL_ERROR", "message": "Unexpected server error."}

    def target():
        _current.set(job)
        try:
            with memory.track() as tracker:  # the job's peak RSS, logged at the end
                status, result, error = execute()
            store.finish(job, status, result=result, error=error, peak_mb=tracker.peak_mb)
        finally:
            if on_exit:
                on_exit()

    logger.info("Job %s started: %s for user %s.", job.id, job.kind, job.user_id)
    thread = threading.Thread(target=contextvars.Context().run, args=(target,), name=f"job-{job.id[:8]}", daemon=True)
    thread.start()
    return thread


# --- progress hooks for the work code (no-ops outside a job) -----------------

def current_job() -> Job | None:
    return _current.get()


def check_cancelled() -> None:
    """Raises JobCancelled if the job was cancelled or has run past MAX_RUNTIME_SECONDS."""
    job = _current.get()
    if job is None:
        return
    store.enforce_timeout(job)
    if job.cancel_event.is_set():
        raise JobCancelled()


def set_stage(stage: str) -> None:
    check_cancelled()
    job = _current.get()
    if job is None:
        return

    changed = []

    def change(j: Job) -> bool:
        if j.stage == stage:
            return False
        j.stage = stage
        changed.append(True)
        return True

    store._update(job, change)
    if changed:
        logger.info("Job %s: stage %s after %.1fs (user %s).", job.id, stage, store._elapsed(job), job.user_id)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("Job %s: memory %.0f MB at stage %s (peak %.0f MB).",
                         job.id, memory.rss_mb(), stage, memory.current_peak_mb() or 0)


def add_total(units: int) -> None:
    job = _current.get()
    if job is not None and units > 0:
        store._update(job, lambda j: setattr(j, "total", j.total + units) or True)


def advance(units: int = 1) -> None:
    check_cancelled()
    job = _current.get()
    if job is None or units <= 0:
        return

    def change(j: Job) -> bool:
        new = min(j.total, j.current + units)
        if new <= j.current:
            return False
        j.current = new
        return True

    store._update(job, change)


def set_questions(count: int) -> None:
    """Questions kept so far (may go down when give-aways are dropped)."""
    job = _current.get()
    if job is not None:
        def change(j: Job) -> bool:
            j.questions_so_far = count
            if "questions_kept" in j.detail:
                j.detail["questions_kept"] = count
            return True
        store._update(job, change)


def add_questions(count: int) -> None:
    job = _current.get()
    if job is not None and count:
        def change(j: Job) -> bool:
            j.questions_so_far = (j.questions_so_far or 0) + count
            if "questions_kept" in j.detail:
                j.detail["questions_kept"] += count
            return True
        store._update(job, change)


def _count(**changes: int) -> None:
    """Adds to the job's detail counters."""
    job = _current.get()
    if job is None:
        return

    def change(j: Job) -> bool:
        for key, value in changes.items():
            j.detail[key] = (j.detail.get(key) or 0) + value
        return True

    store._update(job, change)


def _set_detail(**values) -> None:
    job = _current.get()
    if job is not None:
        store._update(job, lambda j: j.detail.update(values) or True)


# Parse.

def set_unit(unit: str) -> None:
    """What a "page" is for this file: "page", "slide", "paragraph" or "image"."""
    _set_detail(unit=unit)


def pages_found(count: int) -> None:
    add_total(count)
    _count(pages_total=count)


def page_done() -> None:
    advance()
    _count(pages_done=1)


def images_expected(count: int) -> None:
    """Pre-scan result: candidate images in the file, counted without decoding.

    Sets detail.images_total before any page is read. From then on it can
    only go down (images_found), never up.
    """
    job = _current.get()
    if job is None:
        return

    def change(j: Job) -> bool:
        j.detail["images_total"] = max(0, count)
        j.images_prescanned = True
        return True

    store._update(job, change)


def images_found(count: int) -> None:
    """Images that will actually be read (after the decorative/repeat filters and
    the per-file limit); each is 2 progress units: its OCR, then its resolution.

    Lowers detail.images_total to this number; never raises it above the pre-scan.
    """
    add_total(2 * count)
    job = _current.get()
    if job is None:
        return

    def change(j: Job) -> bool:
        if j.images_prescanned:
            if count > j.detail["images_total"]:
                logger.warning("Job %s: %d images to read, pre-scan counted %d; keeping %d.",
                               j.id, count, j.detail["images_total"], j.detail["images_total"])
            j.detail["images_total"] = min(j.detail["images_total"], count)
        else:
            j.detail["images_total"] += count
        j.detail["images_done"] = min(j.detail["images_done"], j.detail["images_total"])
        return True

    store._update(job, change)


def image_ocr_done() -> None:
    advance()


def images_done(count: int = 1) -> None:
    """Images fully handled (OCR text kept, or the vision description done).
    Never counts past images_total."""
    advance(count)
    job = _current.get()
    if job is None or count <= 0:
        return

    def change(j: Job) -> bool:
        j.detail["images_done"] = min(j.detail["images_done"] + count, j.detail["images_total"])
        return True

    store._update(job, change)


# Generate.

def sections_found(count: int, target: int) -> None:
    add_total(count)
    _count(sections_total=count)
    _set_detail(target=target)


def section_done(questions_kept: int) -> None:
    advance()
    _count(sections_done=1)
    add_questions(questions_kept)


def top_up_calls(count: int) -> None:
    add_total(count)


def top_up_done() -> None:
    advance()
