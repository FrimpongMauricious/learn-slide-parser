"""FastAPI microservice that parses lecture/study material into structured,
per-slide or per-page text content. Intended to be called internally by a
Spring Boot backend — no auth or persistence layer here, just parsing.
"""
import logging
import os
import shutil
import tempfile
import time

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from parsers.docx_parser import parse_docx
from parsers.image_parser import parse_image
from parsers.pdf_parser import parse_pdf
from parsers.pptx_parser import parse_pptx
from utils.concurrency import MAX_CONCURRENT_AI_CALLS, run_in_order
from utils.image_understanding import process_sections
from utils.legacy_converter import convert_legacy_office
from utils.question_generator import (
    REFUSED,
    SKIPPED_SHORT,
    TRANSIENT_FAILURE,
    AIServiceUnavailableError,
    generate_questions_for_slide,
    get_ai_client,
    should_skip_slide,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Hard cap on questions per /generate-questions request. Once reached, no
# further sections are sent to the model, so a long document can't run up cost.
MAX_QUESTIONS_PER_REQUEST = 40

app = FastAPI(title="Slide Parser Service")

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


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/parse")
async def parse(file: UploadFile = File(...)):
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

    parser = SUPPORTED_TYPES[file_type]["parser"]

    # Persist the upload (and, for legacy formats, its converted copy) inside
    # a dedicated temp directory so libraries that need a real filesystem
    # path (python-pptx, fitz, python-docx, Pillow, LibreOffice) can open it.
    started = time.perf_counter()
    stats: dict = {}
    slides: list[dict] = []
    outcome = "error"
    tmp_dir = tempfile.mkdtemp(prefix="slide_parser_")
    try:
        contents = await file.read()
        upload_path = os.path.join(tmp_dir, f"upload{ext}")
        with open(upload_path, "wb") as tmp_file:
            tmp_file.write(contents)

        if is_legacy:
            parse_path = convert_legacy_office(upload_path, file_type)
        else:
            parse_path = upload_path

        # Parsing, OCR and image-description calls are blocking; run them off
        # the event loop.
        slides = await run_in_threadpool(lambda: process_sections(parser(parse_path), stats))
        outcome = "200"
    except HTTPException:
        raise
    except AIServiceUnavailableError as exc:
        # Account-level failure while describing images (bad key, billing,
        # model not found): same 503 as /generate-questions.
        logger.error("AI image description unavailable: %s", exc)
        outcome = "503"
        return _ai_unavailable_response()
    except Exception as exc:
        outcome = "422"
        raise HTTPException(
            status_code=422,
            detail=f"Failed to parse file '{file.filename}': {exc}",
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        logger.info(
            "parse: %s, %d sections, %d images (%d skipped, %d OCR, %d vision calls), "
            "OCR %.1fs, vision %.1fs, %.1fs total, %s",
            file_type, len(slides), stats.get("images", 0), stats.get("images_skipped", 0),
            stats.get("images_ocr", 0), stats.get("vision_calls", 0),
            stats.get("ocr_seconds", 0.0), stats.get("vision_seconds", 0.0),
            time.perf_counter() - started, outcome,
        )

    return JSONResponse(
        {
            "filename": file.filename,
            "file_type": file_type,
            "slide_count": len(slides),
            "slides": slides,
        }
    )


# --- /generate-questions -----------------------------------------------
# Request/response models mirror the /parse response shape so the two
# endpoints can be chained directly (parse a file, then feed the result
# straight into question generation).


class SlideIn(BaseModel):
    slide_number: int
    text: str


class ParsedFileIn(BaseModel):
    filename: str
    file_type: str
    slide_count: int
    slides: list[SlideIn]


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


def _ai_unavailable_response() -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={
            "detail": "AI question generation is temporarily unavailable.",
            "code": "AI_UNAVAILABLE",
        },
    )


@app.post("/generate-questions", response_model=GenerateQuestionsResponse)
def generate_questions(parsed: ParsedFileIn):
    # Missing/invalid API key affects every slide identically, so fail fast
    # with one clear error instead of repeating the same failure per slide.
    try:
        client = get_ai_client()
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    started = time.perf_counter()
    all_questions: list[dict] = []
    statuses: list[str] = []
    api_calls = 0
    outcome = "200"
    slides = parsed.slides
    try:
        # Sections are processed in batches of up to MAX_CONCURRENT_AI_CALLS
        # sections that need a Claude call (too-short sections ride along
        # free). Each batch runs concurrently; results are merged in section
        # order, and no new batch starts once the question cap is reached.
        next_index = 0
        while next_index < len(slides):
            if len(all_questions) >= MAX_QUESTIONS_PER_REQUEST:
                logger.info(
                    "Reached the cap of %d questions; not sending the remaining %d section(s) "
                    "(from slide %d) to the model.",
                    MAX_QUESTIONS_PER_REQUEST, len(slides) - next_index, slides[next_index].slide_number,
                )
                break

            batch = []
            needs_call = 0
            while next_index < len(slides) and needs_call < MAX_CONCURRENT_AI_CALLS:
                slide = slides[next_index]
                batch.append(slide)
                next_index += 1
                needs_call += not should_skip_slide(slide.text)

            # Per-slide Claude API errors, invalid JSON, and schema-validation
            # failures are logged and treated as "no questions for this slide"
            # so one bad slide can't sink the batch. Account-level errors
            # raise, cancelling the batch's pending calls.
            results = run_in_order(
                lambda s: generate_questions_for_slide(client, s.slide_number, s.text),
                batch,
                MAX_CONCURRENT_AI_CALLS,
            )
            for result in results:
                statuses.append(result.status)
                api_calls += result.api_calls
                remaining = MAX_QUESTIONS_PER_REQUEST - len(all_questions)
                all_questions.extend(result.questions[:remaining])

        # Slides too short to send, or refused by the model, aren't failures. If
        # every other slide failed transiently (connection, timeout, overload,
        # rate limit, 5xx) after retries, the AI is effectively down: report that
        # instead of a 200 with zero questions that looks like "no content".
        attempted = [s for s in statuses if s not in (SKIPPED_SHORT, REFUSED)]
        if attempted and all(s == TRANSIENT_FAILURE for s in attempted):
            logger.error(
                "AI question generation unavailable: all %d slide(s) sent to Claude failed "
                "with transient errors after retries.",
                len(attempted),
            )
            outcome = "503 (all transient failures)"
            return _ai_unavailable_response()
    except AIServiceUnavailableError as exc:
        # Account-level failure (quota exhausted, bad key): every remaining
        # slide would fail the same way, so stop and report the outage
        # instead of returning an empty result that looks like "no content".
        logger.error("AI question generation unavailable: %s", exc)
        outcome = "503 (account-level error)"
        return _ai_unavailable_response()
    finally:
        logger.info(
            "generate-questions: %d sections, %d processed, %d calls, %d questions, %.1fs total, %s",
            len(slides), len(statuses), api_calls, len(all_questions),
            time.perf_counter() - started, outcome,
        )

    return GenerateQuestionsResponse(
        filename=parsed.filename,
        total_questions_generated=len(all_questions),
        questions=all_questions,
    )
