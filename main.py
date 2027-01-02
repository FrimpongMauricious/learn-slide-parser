"""FastAPI microservice that parses lecture/study material into structured,
per-slide or per-page text content. Intended to be called internally by a
Spring Boot backend and the app. /parse and /generate-questions require the
backend's JWT access token (see utils/auth.py); there is no persistence here.
"""
import logging
import os
import shutil
import tempfile
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from parsers.docx_parser import parse_docx
from parsers.image_parser import parse_image
from parsers.pdf_parser import parse_pdf
from parsers.pptx_parser import parse_pptx
from utils.answer_quality import (
    arrange_deck,
    correct_longest_rate,
    flagged_budget,
    format_stats,
    position_counts,
    question_flags,
    request_rng,
)
from utils import jobs, memory, tickets
from utils.auth import check_generate_limit, require_user
from utils.tickets import Ticket, TicketError, generate_ticket, parse_ticket
from utils.concurrency import MAX_CONCURRENT_AI_CALLS, run_in_order
from utils.image_understanding import process_sections
from utils.legacy_converter import convert_legacy_office
from utils.option_repair import repair_deck
from utils.question_allocation import (
    DEFAULT_TARGET_COUNT,
    MAX_AVOID_QUESTIONS,
    MAX_TARGET_COUNT,
    avoid_for_section,
    distribute,
    is_near_duplicate,
    matches_any,
    section_capacity,
)
from utils.question_generator import (
    REFUSED,
    SKIPPED_SHORT,
    SUCCEEDED,
    TRANSIENT_FAILURE,
    AIServiceUnavailableError,
    generate_questions_for_slide,
    question_start,
    get_ai_client,
    should_skip_slide,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@asynccontextmanager
async def _lifespan(_app: FastAPI):
    # Idle memory once everything is imported: the baseline that files add to
    # (compare with MAX_RSS_MB and the instance's limit).
    logger.info("Startup memory: %.0f MB RSS (memory limit for files %.0f MB).",
                memory.rss_mb(), memory.MAX_RSS_MB)
    yield


app = FastAPI(title="Slide Parser Service", lifespan=_lifespan)

# Maps a detected file_type to (parser function, extensions, mime types).
SUPPORTED_TYPES = {
    "pptx": {
        "parser": parse_pptx,
        "extensions": (".pptx",),
        "mimetypes": (
            "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        ),
    },
    "pdf": {
        "parser": parse_pdf,
        "extensions": (".pdf",),
        "mimetypes": ("application/pdf",),
    },
    "docx": {
        "parser": parse_docx,
        "extensions": (".docx",),
        "mimetypes": (
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ),
    },
    "image": {
        "parser": parse_image,
        "extensions": (".png", ".jpg", ".jpeg"),
        "mimetypes": ("image/png", "image/jpeg"),
    },
}

# Legacy Office formats we accept by converting them to a modern format first
# (via LibreOffice, see utils/legacy_converter.py) and then reusing the
# existing parser for the resolved type below.
# What a "page" is in a job's progress detail, per file type.
PAGE_UNITS = {"pdf": "page", "pptx": "slide", "docx": "paragraph", "image": "image"}

LEGACY_EXTENSIONS = {
    ".ppt": "pptx",
    ".doc": "docx",
}


def detect_file_type(filename: str, content_type: str | None) -> str | None:
    """Detect the file type from its extension, falling back to MIME type."""
    _, ext = os.path.splitext(filename or "")
    ext = ext.lower()

    for file_type, info in SUPPORTED_TYPES.items():
        if ext in info["extensions"]:
            return file_type

    if content_type:
        for file_type, info in SUPPORTED_TYPES.items():
            if content_type in info["mimetypes"]:
                return file_type

    return None


@app.exception_handler(TicketError)
async def _ticket_error(_request, exc: TicketError):
    return JSONResponse(status_code=exc.status, content={"detail": exc.message, "code": exc.code})


@app.get("/health")
def health():
    return {"status": "ok"}


class ServiceError(Exception):
    """A request failure shared by the sync endpoints and jobs: HTTP status, code, message."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


AI_UNAVAILABLE_MESSAGE = "AI question generation is temporarily unavailable."


# Errors the sync endpoints return with their code (others keep the plain
# {"detail"} body they always had).
CODED_ERRORS = {"FILE_TOO_LARGE", "FILE_TOO_COMPLEX"}

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "20"))
UPLOAD_CHUNK_BYTES = 1024 * 1024


def _service_error_response(exc: ServiceError) -> JSONResponse:
    """The sync endpoints' response for a ServiceError, exactly as before jobs existed."""
    if exc.code == "AI_UNAVAILABLE":
        return _ai_unavailable_response()
    if exc.code in CODED_ERRORS:
        return JSONResponse(status_code=exc.status, content={"detail": exc.message, "code": exc.code})
    raise HTTPException(status_code=exc.status, detail=exc.message)


@app.exception_handler(ServiceError)
async def _service_error(_request, exc: ServiceError):
    """A ServiceError raised before work starts (e.g. FILE_TOO_LARGE while saving)."""
    return JSONResponse(status_code=exc.status, content={"detail": exc.message, "code": exc.code})


def _upload_type(file: UploadFile) -> tuple[str, str, bool]:
    """(extension, file_type, is_legacy) for an upload; 400 if unsupported."""
    _, ext = os.path.splitext(file.filename or "")
    ext = ext.lower()

    # Legacy .ppt/.doc uploads resolve straight to the modern type they'll be
    # converted to (e.g. "pptx"), so the rest of the pipeline treats them
    # identically to a native .pptx/.docx upload.
    is_legacy = ext in LEGACY_EXTENSIONS
    if is_legacy:
        file_type = LEGACY_EXTENSIONS[ext]
    else:
        file_type = detect_file_type(file.filename, file.content_type)

    if file_type is None:
        supported = ", ".join(list(SUPPORTED_TYPES.keys()) + [e.lstrip(".") for e in LEGACY_EXTENSIONS])
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Supported types: {supported}",
        )
    return ext, file_type, is_legacy


async def _save_upload(file: UploadFile, ext: str) -> tuple[str, str]:
    """Persists the upload in a new temp directory; returns (tmp_dir, path).

    Libraries that need a real filesystem path (python-pptx, fitz,
    python-docx, Pillow, LibreOffice) open it from there; for legacy formats
    the converted copy goes in the same directory.
    """
    tmp_dir = tempfile.mkdtemp(prefix="slide_parser_")
    try:
        upload_path = os.path.join(tmp_dir, f"upload{ext}")
        # Copied in chunks (never the whole file in memory), stopping as soon
        # as it passes the size limit.
        limit = MAX_UPLOAD_MB * 1024 * 1024
        written = 0
        with open(upload_path, "wb") as tmp_file:
            while chunk := await file.read(UPLOAD_CHUNK_BYTES):
                written += len(chunk)
                if written > limit:
                    raise ServiceError(
                        413, "FILE_TOO_LARGE",
                        f"This file is larger than {MAX_UPLOAD_MB} MB. Please upload a smaller file.",
                    )
                tmp_file.write(chunk)
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return tmp_dir, upload_path


def run_parse(upload_path: str, filename: str | None, file_type: str, is_legacy: bool) -> dict:
    """Blocking: converts (legacy), parses, reads images. Returns the /parse body.

    Raises ServiceError (503 AI_UNAVAILABLE, 422 PARSE_FAILED). Reports job
    progress when run as a job (utils.jobs).
    """
    parser = SUPPORTED_TYPES[file_type]["parser"]
    started = time.perf_counter()
    stats: dict = {}
    slides: list[dict] = []
    outcome = "error"
    tracking = memory.track()  # peak RSS for the summary line (and the memory limit)
    tracker = tracking.__enter__()
    try:
        jobs.set_stage("reading")
        jobs.set_unit(PAGE_UNITS[file_type])
        if is_legacy:
            parse_path = convert_legacy_office(upload_path, file_type)
        else:
            parse_path = upload_path
        slides = process_sections(parser(parse_path), stats)
        jobs.set_stage("finishing")
        outcome = "200"
    except jobs.JobCancelled:
        outcome = "cancelled"
        raise
    except memory.FileTooComplex:
        outcome = "422 (memory limit)"
        raise ServiceError(422, "FILE_TOO_COMPLEX", memory.FILE_TOO_COMPLEX_MESSAGE)
    except HTTPException:
        raise
    except AIServiceUnavailableError as exc:
        # Account-level failure while describing images (bad key, billing,
        # model not found): same 503 as /generate-questions.
        logger.error("AI image description unavailable: %s", exc)
        outcome = "503"
        raise ServiceError(503, "AI_UNAVAILABLE", AI_UNAVAILABLE_MESSAGE)
    except Exception as exc:
        outcome = "422"
        raise ServiceError(422, "PARSE_FAILED", f"Failed to parse file '{filename}': {exc}")
    finally:
        tracking.__exit__(None, None, None)
        logger.info(
            "parse: %s, %d sections, %d images (%d skipped, %d OCR, %d vision calls), "
            "OCR %.1fs, vision %.1fs, %.1fs total, peak memory %.0f MB, %s",
            file_type, len(slides), stats.get("images", 0), stats.get("images_skipped", 0),
            stats.get("images_ocr", 0), stats.get("vision_calls", 0),
            stats.get("ocr_seconds", 0.0), stats.get("vision_seconds", 0.0),
            time.perf_counter() - started, tracker.peak_mb, outcome,
        )

    return {
        "filename": filename,
        "file_type": file_type,
        "slide_count": len(slides),
        "slides": slides,
    }


@app.post("/parse")
async def parse(file: UploadFile = File(...), user_id: str = Depends(require_user),
                ticket: Ticket | None = Depends(parse_ticket)):
    ext, file_type, is_legacy = _upload_type(file)
    claim = tickets.claim(ticket, tickets.PARSE)
    try:
        tmp_dir, upload_path = await _save_upload(file, ext)
    except BaseException:
        if claim:
            claim.release()  # nothing was read: the ticket isn't used
        raise
    succeeded = False
    try:
        # Parsing, OCR and image-description calls are blocking; run them off
        # the event loop.
        body = await run_in_threadpool(run_parse, upload_path, file.filename, file_type, is_legacy)
        succeeded = True
    except ServiceError as exc:
        return _service_error_response(exc)
    finally:
        if claim:
            claim.finish(succeeded)
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return JSONResponse(body)


# --- /generate-questions -----------------------------------------------
# Request/response models mirror the /parse response shape so the two
# endpoints can be chained directly (parse a file, then feed the result
# straight into question generation).


class SlideIn(BaseModel):
    slide_number: int
    text: str


class AvoidQuestionIn(BaseModel):
    question_text: str
    slide_number: int | None = None


class ParsedFileIn(BaseModel):
    filename: str
    file_type: str
    slide_count: int
    slides: list[SlideIn]
    # How many questions to generate in total (fewer if the content can't
    # support that many). MAX_TARGET_COUNT is the hard limit per request.
    target_count: int = Field(DEFAULT_TARGET_COUNT, ge=1, le=MAX_TARGET_COUNT)
    # Questions already in the deck, to regenerate different ones: plain
    # strings, or {"question_text", "slide_number"} objects (both may be mixed).
    avoid_questions: list[str | AvoidQuestionIn] | None = Field(None, max_length=MAX_AVOID_QUESTIONS)


class GeneratedQuestionOut(BaseModel):
    slide_number: int
    question_text: str
    options: list[str]
    correct_answer: str
    difficulty: str
    topic_tag: str


class GenerateQuestionsResponse(BaseModel):
    filename: str
    total_questions_generated: int
    questions: list[GeneratedQuestionOut]
    requested_count: int
    content_limited: bool  # true when fewer than requested_count were generated


def _ai_unavailable_response() -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={
            "detail": "AI question generation is temporarily unavailable.",
            "code": "AI_UNAVAILABLE",
        },
    )


@app.post("/generate-questions", response_model=GenerateQuestionsResponse)
def generate_questions(parsed: ParsedFileIn, user_id: str = Depends(require_user),
                       ticket: Ticket | None = Depends(generate_ticket)):
    claim = tickets.claim(ticket, tickets.GENERATE)
    try:
        # Each request spends AI credit: cap it per user (429 past the limit),
        # a second safety net behind the tickets.
        check_generate_limit(user_id)
    except HTTPException:
        if claim:
            claim.release()
        raise
    succeeded = False
    try:
        response = run_generation(parsed)
        succeeded = True
        return response
    except ServiceError as exc:
        return _service_error_response(exc)
    finally:
        if claim:
            claim.finish(succeeded)


def run_generation(parsed: ParsedFileIn) -> GenerateQuestionsResponse:
    """Blocking: generates the deck. Raises ServiceError (503 AI_UNAVAILABLE,
    500 AI_NOT_CONFIGURED). Reports job progress when run as a job (utils.jobs).
    """
    # Missing/invalid API key affects every slide identically, so fail fast
    # with one clear error instead of repeating the same failure per slide.
    try:
        client = get_ai_client()
    except RuntimeError as exc:
        raise ServiceError(500, "AI_NOT_CONFIGURED", str(exc))

    started = time.perf_counter()
    target = parsed.target_count
    slides = parsed.slides
    word_counts = [len(slide.text.split()) for slide in slides]

    # Questions already in the deck: shown to the model (per section) and
    # used to drop generated questions that repeat them.
    avoid: list[tuple[str, int | None]] = []
    for item in parsed.avoid_questions or []:
        text, number = (item, None) if isinstance(item, str) else (item.question_text, item.slide_number)
        if text.strip():
            avoid.append((text.strip(), number))
    avoid_texts = [text for text, _ in avoid]
    avoid_in_prompt = [avoid_for_section(slide.text, slide.slide_number, avoid) for slide in slides]
    if avoid:
        logger.info("Avoiding %d existing question(s) from the deck.", len(avoid))

    def drop_avoided(i: int, questions: list[dict]) -> list[dict]:
        kept = []
        for question in questions:
            if matches_any(question["question_text"], avoid_texts):
                logger.info(
                    "Slide %d: dropped question repeating one already in the deck: %s",
                    slides[i].slide_number, question["question_text"],
                )
            else:
                kept.append(question)
        return kept

    # 1. Allocate target_count across usable sections, in proportion to their
    #    length and within each section's capacity (1 question per 50 words,
    #    1..8). Too-short sections get nothing and are never sent.
    capacities = [
        0 if should_skip_slide(slide.text) else section_capacity(words)
        for slide, words in zip(slides, word_counts)
    ]
    for slide, capacity in zip(slides, capacities):
        if capacity == 0:
            logger.info("Slide %d: skipped (too little content to quiz on).", slide.slide_number)
    allocation = distribute(target, word_counts, capacities)
    total_capacity = sum(capacities)
    usable = sum(1 for capacity in capacities if capacity)
    logger.info(
        "Allocating %d question(s) over %d usable section(s), content capacity %d: %s",
        target, usable, total_capacity,
        ", ".join(f"slide {s.slide_number}={a}/{c}" for s, a, c in zip(slides, allocation, capacities) if c),
    )

    per_section: dict[int, list[dict]] = {i: [] for i in range(len(slides))}
    statuses: dict[int, str] = {}
    # Sections whose first answer had questions (before repeats were dropped):
    # those can be topped up; an empty answer means nothing teachable.
    answered: set[int] = set()
    api_calls = topup_calls = repair_calls = 0
    outcome = "200"
    rng = request_rng()
    generated: list[dict] = []  # every accepted question as the model wrote it (for the stats)
    flagged = repaired = dropped_giveaways = 0
    try:
        # 2. First pass: every section with an allocation, MAX_CONCURRENT_AI_CALLS
        #    at a time. Per-slide API errors, invalid JSON and schema failures
        #    are logged and give "no questions for this slide"; account-level
        #    errors raise, cancelling pending calls.
        first_pass = [i for i in range(len(slides)) if allocation[i] > 0]
        jobs.set_stage("writing")
        jobs.sections_found(len(first_pass), target)

        def write_section(i: int):
            result = generate_questions_for_slide(
                client, slides[i].slide_number, slides[i].text, allocation[i],
                avoid_questions=avoid_in_prompt[i] or None,
            )
            kept = drop_avoided(i, result.questions)
            jobs.section_done(questions_kept=len(kept))
            return result, kept

        results = run_in_order(write_section, first_pass, MAX_CONCURRENT_AI_CALLS)
        for i, (result, kept) in zip(first_pass, results):
            statuses[i] = result.status
            api_calls += result.api_calls
            # A section that only produced unusable questions (answer not in
            # its options, etc.) still has content: let the top-up round ask again.
            if result.questions or result.dropped_invalid:
                answered.add(i)
            per_section[i] = kept

        # Refused slides aren't failures. If every other slide sent to Claude
        # failed transiently (connection, timeout, overload, rate limit, 5xx)
        # after retries, the AI is effectively down: report that instead of a
        # 200 with zero questions that looks like "no content".
        attempted = [status for status in statuses.values() if status not in (SKIPPED_SHORT, REFUSED)]
        if attempted and all(status == TRANSIENT_FAILURE for status in attempted):
            logger.error(
                "AI question generation unavailable: all %d slide(s) sent to Claude failed "
                "with transient errors after retries.",
                len(attempted),
            )
            outcome = "503 (all transient failures)"
            raise ServiceError(503, "AI_UNAVAILABLE", AI_UNAVAILABLE_MESSAGE)

        # Give-away check: questions whose correct answer stands out by length
        # or by repeating the stem get their options rewritten in ONE batched
        # call. Still-flagged ones are kept while under 20% of the deck, else
        # dropped (the top-up round below can replace them).
        jobs.set_stage("checking_quality")
        first = [(i, q) for i in range(len(slides)) for q in per_section[i]]
        generated.extend(q for _, q in first)
        budget = flagged_budget(min(target, total_capacity))
        repair = repair_deck(client, [q for _, q in first], budget)
        repair_calls = repair.api_calls
        api_calls += repair.api_calls
        flagged, repaired, dropped_giveaways = repair.flagged, repair.repaired, repair.dropped
        budget_left = max(0, budget - repair.kept_flagged)
        per_section = {i: [] for i in range(len(slides))}
        for (i, _), question in zip(first, repair.questions):
            if question is not None:
                per_section[i].append(question)
        jobs.set_questions(sum(len(questions) for questions in per_section.values()))

        # 3. One top-up round if short of the target: sections that produced
        #    questions but are below capacity are asked for NEW questions
        #    (shown their existing ones and the deck's), the shortfall split
        #    the same way.
        total = sum(len(questions) for questions in per_section.values())
        if total < target:
            headroom = [
                capacities[i] - len(per_section[i])
                if statuses.get(i) == SUCCEEDED and i in answered else 0
                for i in range(len(slides))
            ]
            topup = distribute(target - total, word_counts, headroom)
            topup_sections = [i for i in range(len(slides)) if topup[i] > 0]
            if topup_sections:
                logger.info(
                    "Top-up round: %d of %d question(s) so far; asking for %d more from %s.",
                    total, target, target - total,
                    ", ".join(f"slide {slides[i].slide_number}={topup[i]}" for i in topup_sections),
                )
                jobs.set_stage("topping_up")
                jobs.top_up_calls(len(topup_sections))

                def top_up_section(i: int):
                    result = generate_questions_for_slide(
                        client, slides[i].slide_number, slides[i].text, topup[i],
                        avoid_questions=[q["question_text"] for q in per_section[i]] + avoid_in_prompt[i],
                    )
                    jobs.top_up_done()
                    return result

                results = run_in_order(top_up_section, topup_sections, MAX_CONCURRENT_AI_CALLS)
                accepted = [q for questions in per_section.values() for q in questions]
                for i, result in zip(topup_sections, results):
                    api_calls += result.api_calls
                    topup_calls += result.api_calls
                    for question in drop_avoided(i, result.questions):
                        if is_near_duplicate(question, accepted):
                            logger.info(
                                "Slide %d: dropped top-up question as a near-duplicate: %s",
                                slides[i].slide_number, question["question_text"],
                            )
                            continue
                        generated.append(question)
                        # Top-up questions aren't repaired (one repair call per
                        # request); give-aways use what's left of the budget.
                        flags = question_flags(question)
                        if flags:
                            flagged += 1
                            if budget_left == 0:
                                dropped_giveaways += 1
                                logger.warning(
                                    "Slide %d: dropped top-up question %r: give-away (%s).",
                                    slides[i].slide_number, question_start(question["question_text"]), ", ".join(flags),
                                )
                                continue
                            budget_left -= 1
                        per_section[i].append(question)
                        accepted.append(question)
                        jobs.add_questions(1)
    except jobs.JobCancelled:
        outcome = "cancelled"
        raise
    except AIServiceUnavailableError as exc:
        # Account-level failure (quota exhausted, bad key): every remaining
        # slide would fail the same way, so stop and report the outage
        # instead of returning an empty result that looks like "no content".
        logger.error("AI question generation unavailable: %s", exc)
        outcome = "503 (account-level error)"
        raise ServiceError(503, "AI_UNAVAILABLE", AI_UNAVAILABLE_MESSAGE)
    finally:
        logger.info(
            "generate-questions: %d sections, %d usable, target %d, %d calls (%d top-up, %d repair), "
            "%d questions, %.1fs total, %s",
            len(slides), usable, target, api_calls, topup_calls, repair_calls,
            sum(len(questions) for questions in per_section.values()),
            time.perf_counter() - started, outcome,
        )

    # Section order, first-pass questions before top-up ones; never above target.
    jobs.set_stage("finishing")
    all_questions = [q for i in range(len(slides)) for q in per_section[i]][:target]

    # Balanced correct-answer letters across the deck (seeded per request).
    before = correct_longest_rate(generated)
    all_questions, exceptions = arrange_deck(all_questions, rng)
    if all_questions:
        logger.info(format_stats(
            position_counts(all_questions), before, correct_longest_rate(all_questions),
            flagged, repaired, dropped_giveaways, exceptions,
        ))

    jobs.set_questions(len(all_questions))
    content_limited = len(all_questions) < target
    if content_limited:
        logger.info(
            "Requested %d, generated %d: content capacity %d over %d usable section(s)%s.",
            target, len(all_questions), total_capacity, usable,
            f", {len(avoid)} existing question(s) avoided" if avoid else "",
        )

    return GenerateQuestionsResponse(
        filename=parsed.filename,
        total_questions_generated=len(all_questions),
        questions=all_questions,
        requested_count=target,
        content_limited=content_limited,
    )


# --- background jobs ------------------------------------------------------
# Same work as /parse and /generate-questions, run in a background thread
# with live progress (utils/jobs.py). The sync endpoints above are unchanged.


@app.exception_handler(jobs.TooManyJobs)
async def _too_many_jobs(_request, _exc):
    return JSONResponse(
        status_code=429,
        content={
            "detail": f"You already have {jobs.MAX_RUNNING_JOBS_PER_USER} jobs running. "
                      "Wait for one to finish or cancel it.",
            "code": "TOO_MANY_JOBS",
        },
    )


def _as_job(work):
    """Turns a ServiceError from the shared work into a failed job with the same code."""
    def run():
        try:
            return work()
        except ServiceError as exc:
            raise jobs.JobFailed(exc.code, exc.message)
    return run


def _accepted(job: jobs.Job) -> JSONResponse:
    return JSONResponse(status_code=202, content={"job_id": job.id})


def _claim_for_job(ticket: Ticket | None, step: str, user_id: str, kind: str) -> tuple[jobs.Job, "tickets.Claim | None"]:
    """Claims the ticket for this step, then creates the job it is used by."""
    claim = tickets.claim(ticket, step)
    try:
        job = jobs.store.create(user_id, kind)
    except BaseException:
        if claim:
            claim.release()
        raise
    if claim:
        claim.attach(job)  # the job's status now says if a retry is allowed
    return job, claim


def _abandon(job: jobs.Job, claim: "tickets.Claim | None") -> None:
    """The job never started its work: remove it and give the ticket use back."""
    jobs.store.discard(job)
    if claim:
        claim.release()


@app.post("/parse/jobs", status_code=202)
async def parse_job(file: UploadFile = File(...), user_id: str = Depends(require_user),
                    ticket: Ticket | None = Depends(parse_ticket)):
    ext, file_type, is_legacy = _upload_type(file)
    job, claim = _claim_for_job(ticket, tickets.PARSE, user_id, "parse")
    try:
        tmp_dir, upload_path = await _save_upload(file, ext)
    except BaseException:
        _abandon(job, claim)
        raise
    jobs.run(
        job,
        _as_job(lambda: run_parse(upload_path, file.filename, file_type, is_legacy)),
        on_exit=lambda: shutil.rmtree(tmp_dir, ignore_errors=True),
    )
    return _accepted(job)


@app.post("/generate-questions/jobs", status_code=202)
def generate_questions_job(parsed: ParsedFileIn, user_id: str = Depends(require_user),
                           ticket: Ticket | None = Depends(generate_ticket)):
    job, claim = _claim_for_job(ticket, tickets.GENERATE, user_id, "generate")
    try:
        check_generate_limit(user_id)  # counts toward the same hourly limit
    except HTTPException:
        _abandon(job, claim)
        raise
    jobs.run(job, _as_job(lambda: run_generation(parsed).model_dump(mode="json")))
    return _accepted(job)


def _own_job(job_id: str, user_id: str) -> jobs.Job:
    job = jobs.store.get(user_id, job_id)
    if job is None:  # unknown, expired, lost in a restart, or someone else's
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


@app.get("/jobs/{job_id}")
async def get_job(job_id: str, user_id: str = Depends(require_user)):
    return jobs.store.snapshot(_own_job(job_id, user_id))


@app.delete("/jobs/{job_id}")
async def cancel_job(job_id: str, user_id: str = Depends(require_user)):
    job = _own_job(job_id, user_id)
    jobs.store.cancel(job)
    return jobs.store.snapshot(job)
