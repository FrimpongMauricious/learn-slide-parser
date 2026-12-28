"""Turns images found in parsed documents into quizzable text.

Parsers return each section as an ordered list of "parts": text strings and
ImageRef objects. process_sections() then, for every image:

1. Skips tiny or decorative images (under MIN_IMAGE_SIDE px on a side, under
   MIN_IMAGE_BYTES, or the same image appearing MIN_REPEATS_FOR_LOGO+ times in
   the file, e.g. a logo on every slide).
2. Runs Tesseract and routes the image (see route_image): pages with
   OCR_TEXT_PAGE_MIN_WORDS+ words use their OCR text; images with fewer words
   go to vision, except rendered scan pages, which keep their OCR text unless
   they look like a diagram (non-text ink above DIAGRAM_MIN_NON_TEXT_INK), and
   embedded text images (EMBEDDED_TEXT_MIN_WORDS+ words, non-text ink under
   EMBEDDED_TEXT_MAX_NON_TEXT_INK), which use their OCR text.
   Whenever vision isn't used or produces nothing (cap reached, call failed,
   no key, "NONE"), the image's OCR text is kept, so OCR text is never lost.
3. Otherwise sends the image to Claude for a short factual description of
   what it shows and explains, appended as "[Figure: ...]". At most
   MAX_VISION_CALLS_PER_FILE calls per file; images are downscaled so the
   longest side is at most MAX_VISION_SIDE px.

A failed vision call is logged and that image is skipped. Account-level errors
(bad key, billing, model not found) raise AIServiceUnavailableError, exactly
as in question generation.
"""
import base64
import hashlib
import io
import logging
import os
import re
import time
from collections import Counter
from dataclasses import dataclass

import anthropic
import numpy as np
import pytesseract
from PIL import Image, UnidentifiedImageError

from utils import question_generator as qg
from utils import jobs as job_progress
from utils.concurrency import MAX_CONCURRENT_AI_CALLS, MAX_OCR_WORKERS, ai_slot, ocr_slot, run_in_order

logger = logging.getLogger(__name__)

# Tesseract uses OpenMP threads per process. With several OCR jobs running at
# once (MAX_OCR_WORKERS) they compete for cores and each page gets slower, so
# limit every Tesseract process to one thread. Read by each tesseract.exe
# subprocess at start-up.
os.environ.setdefault("OMP_THREAD_LIMIT", "1")

# Tesseract executable: TESSERACT_CMD from the environment (.env, loaded by
# question_generator), e.g. C:\Program Files\Tesseract-OCR\tesseract.exe on
# Windows; otherwise "tesseract" from PATH (Docker/Linux/Mac).
TESSERACT_CMD = os.getenv("TESSERACT_CMD") or "tesseract"
pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

# Decorative-image filters.
MIN_IMAGE_SIDE = 150          # px; skip if width or height is smaller
MIN_IMAGE_BYTES = 2 * 1024    # skip images under 2 KB (clean flat diagrams can be small)
MIN_REPEATS_FOR_LOGO = 3      # same image this many times in one file = logo

# OCR-vs-vision decision.
OCR_TEXT_PAGE_MIN_WORDS = 80     # this many OCR words: use the OCR text, whatever the ink
OCR_MIN_CONFIDENCE = 50       # Tesseract word confidence (0-100)
# Share of dark pixels lying outside recognised word boxes. Above this, a
# low-word rendered page is treated as a diagram/chart. (Scan borders and
# speckle alone can push a text page well past 35%, so this is only used to
# spot real figures, never to override a high word count.)
DIAGRAM_MIN_NON_TEXT_INK = 0.60

# Embedded (non-rendered) images with fewer than OCR_TEXT_PAGE_MIN_WORDS words
# still count as text (a screenshot or photo of a paragraph) if they have at
# least this many words and little ink outside them.
EMBEDDED_TEXT_MIN_WORDS = 40
EMBEDDED_TEXT_MAX_NON_TEXT_INK = 0.35   # strictly under this

# Vision limits.
MAX_VISION_CALLS_PER_FILE = 10
MAX_VISION_SIDE = 1024
VISION_MAX_TOKENS = 2000

VISION_SYSTEM_PROMPT = """You describe images from lecture material so that quiz questions can be written about them.

Write a concise, factual description (at most about 120 words) of what the image shows and explains: the relationships, steps or flow, trends, comparisons, cause and effect, or structure it conveys. Do not just list its labels; explain what they mean together. Use the actual names, values and terms shown.

Describe the content directly, as statements about the subject. Do not begin with "This image shows" or refer to "the image", "the figure" or "the diagram".

If the image has no educational content (a logo, decoration, photo of a person, stock picture, blank or unreadable image), reply with exactly: NONE"""


# Sentence openings that talk about the picture instead of the subject, e.g.
# 'The diagram titled "X" shows ...', 'The bar chart compares ...',
# 'This figure illustrates ...', 'In this diagram, ...'.
_MEDIA_NOUNS = (
    r"diagram|flowchart|flow chart|chart|graph|plot|figure|image|picture|illustration|"
    r"table|screenshot|photo|photograph|infographic|visual|visualization|visualisation"
)
_MEDIA_VERBS = (
    r"shows|depicts|illustrates|presents|displays|represents|compares|explains|describes|"
    r"outlines|summarizes|summarises|demonstrates|contains|lists|highlights|maps|traces|"
    r"visualizes|visualises|gives|provides|is showing"
)
_MEDIA_OPENING_RE = re.compile(
    rf"""^(?:the|this|a|an)\s+(?:[\w-]+\s+){{0,2}}?(?:{_MEDIA_NOUNS})"""
    rf"""(?:\s+(?:titled|entitled|labeled|labelled|called|named)\s+["“']?(?P<title>.+?)["”']?)?"""
    rf""",?\s+(?P<verb>{_MEDIA_VERBS})\s+(?:that\s+)?(?P<rest>.+)$""",
    re.IGNORECASE | re.DOTALL,
)
_MEDIA_PREFIX_RE = re.compile(
    rf"^(?:in|on|from)\s+(?:the|this)\s+(?:[\w-]+\s+)?(?:{_MEDIA_NOUNS}),?\s+(?P<rest>.+)$",
    re.IGNORECASE | re.DOTALL,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def _upper_first(text: str) -> str:
    return text[:1].upper() + text[1:]


def _lower_first(text: str) -> str:
    # Keep acronyms and proper starts like "FCFS" or "I/O" intact.
    if len(text) > 1 and (text[1].isupper() or not text[1].isalpha()):
        return text
    return text[:1].lower() + text[1:]


def _neutralize_sentence(sentence: str) -> str:
    match = _MEDIA_OPENING_RE.match(sentence)
    if match:
        rest = match.group("rest")
        if match.group("verb").lower() == "compares":
            rest = "comparison of " + rest
        title = (match.group("title") or "").strip()
        if title:
            return f"{title}: {_lower_first(rest)}"
        return _upper_first(rest)
    match = _MEDIA_PREFIX_RE.match(sentence)
    if match:
        return _upper_first(match.group("rest"))
    return sentence


def neutralize_description(description: str) -> str:
    """Rewrite sentence openings like "The diagram shows ..." into statements
    about the subject, so the description (and questions written from it)
    don't refer to the picture itself.
    """
    sentences = _SENTENCE_SPLIT_RE.split(description.strip())
    return " ".join(_neutralize_sentence(sentence) for sentence in sentences)


@dataclass
class ImageRef:
    """An image found in a document, in its place among a section's parts."""
    data: bytes
    source: str                   # for logs, e.g. "page 3 image 2"
    standalone: bool = False      # the uploaded file itself is this image
    rendered_page: bool = False   # a whole PDF page rendered to an image (e.g. a scan)


@dataclass
class _FileState:
    """Per-file counters shared across all sections."""
    hash_counts: Counter
    client: anthropic.Anthropic | None = None
    client_unavailable: bool = False


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _open_image(data: bytes) -> Image.Image | None:
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
        return image
    except (UnidentifiedImageError, OSError, ValueError):
        return None


def _skip_reason(ref: ImageRef, image: Image.Image | None, state: _FileState) -> str | None:
    """Why this image should be skipped as tiny/decorative, or None to keep it."""
    if image is None:
        return "unreadable image format"
    if ref.standalone:
        return None  # the user uploaded this image on purpose
    if len(ref.data) < MIN_IMAGE_BYTES:
        return f"under {MIN_IMAGE_BYTES // 1024} KB ({len(ref.data)} bytes)"
    width, height = image.size
    if width < MIN_IMAGE_SIDE or height < MIN_IMAGE_SIDE:
        return f"smaller than {MIN_IMAGE_SIDE}x{MIN_IMAGE_SIDE} px ({width}x{height})"
    repeats = state.hash_counts[_sha256(ref.data)]
    if repeats >= MIN_REPEATS_FOR_LOGO:
        return f"repeated {repeats} times in the file (logo/decoration)"
    return None


def _to_rgb(image: Image.Image) -> Image.Image:
    if image.mode in ("RGB", "L"):
        return image
    if image.mode in ("RGBA", "LA", "P"):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, "white")
        background.paste(rgba, mask=rgba.split()[-1])
        return background
    return image.convert("RGB")


def ocr_image(image: Image.Image) -> tuple[str, int, float]:
    """Run Tesseract. Returns (text, confident word count, non-text ink ratio)."""
    rgb = _to_rgb(image)
    with ocr_slot():
        data = pytesseract.image_to_data(rgb, output_type=pytesseract.Output.DICT)

    gray = np.asarray(rgb.convert("L"))
    dark = gray < 128
    inside_words = np.zeros_like(dark)
    words = 0
    for word, conf, left, top, width, height in zip(
        data["text"], data["conf"], data["left"], data["top"], data["width"], data["height"]
    ):
        if word.strip() and float(conf) >= OCR_MIN_CONFIDENCE:
            words += 1
            inside_words[top : top + height, left : left + width] = True

    total_ink = int(dark.sum())
    non_text_ink = float((dark & ~inside_words).sum()) / total_ink if total_ink else 0.0

    return _text_from_ocr_data(data), words, non_text_ink


def _text_from_ocr_data(data: dict) -> str:
    """Rebuild the page text from image_to_data output (saves a second OCR pass).

    Words are joined by line; paragraphs and blocks are separated by a blank
    line, like image_to_string.
    """
    paragraphs: dict[tuple, dict[int, list[str]]] = {}
    for word, conf, block, par, line in zip(
        data["text"], data["conf"], data["block_num"], data["par_num"], data["line_num"]
    ):
        if word.strip() and float(conf) >= 0:
            paragraphs.setdefault((block, par), {}).setdefault(line, []).append(word.strip())
    return "\n\n".join(
        "\n".join(" ".join(words) for _, words in sorted(lines.items()))
        for _, lines in sorted(paragraphs.items())
    ).strip()


def route_image(words: int, non_text_ink: float, rendered_page: bool) -> tuple[str, str]:
    """Decide how to read an image. Returns ("ocr" | "vision", reason for the log)."""
    ink = f"{non_text_ink:.0%} non-text ink"
    if words >= OCR_TEXT_PAGE_MIN_WORDS:
        return "ocr", f"{words} words"
    if rendered_page:
        # Rendered scan pages: prefer OCR unless the page looks like a figure.
        if words == 0:
            return "vision", f"no OCR text, {ink}"
        if non_text_ink > DIAGRAM_MIN_NON_TEXT_INK:
            return "vision", f"{words} words, {ink}"
        return "ocr", f"{words} words, {ink}, scanned page"
    if words >= EMBEDDED_TEXT_MIN_WORDS and non_text_ink < EMBEDDED_TEXT_MAX_NON_TEXT_INK:
        return "ocr", f"{words} words, {ink}, text image"
    return "vision", f"{words} words, {ink}"


def _prepare_for_vision(image: Image.Image) -> bytes:
    """PNG bytes with the longest side at most MAX_VISION_SIDE px."""
    prepared = _to_rgb(image).copy()
    prepared.thumbnail((MAX_VISION_SIDE, MAX_VISION_SIDE))
    buffer = io.BytesIO()
    prepared.save(buffer, format="PNG")
    return buffer.getvalue()


def _get_client(state: _FileState) -> anthropic.Anthropic | None:
    if state.client is None and not state.client_unavailable:
        try:
            state.client = qg.get_ai_client()
        except RuntimeError as exc:
            # No API key: /parse still works, just without figure descriptions.
            logger.warning("Image descriptions disabled: %s", exc)
            state.client_unavailable = True
    return state.client


def describe_image(client: anthropic.Anthropic, image: Image.Image, source: str) -> str | None:
    """Ask Claude to describe an image. Returns the description, or None.

    Raises:
        AIServiceUnavailableError: on account-level errors (auth, billing,
            model not found). Other failures are logged and return None.
    """
    png = _prepare_for_vision(image)
    started = time.perf_counter()
    try:
        with ai_slot():
            response = client.messages.create(
                model=qg.MODEL,
                max_tokens=VISION_MAX_TOKENS,
                system=VISION_SYSTEM_PROMPT,
                messages=[{
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": base64.standard_b64encode(png).decode("ascii"),
                            },
                        },
                        {"type": "text", "text": "Describe this image as instructed."},
                    ],
                }],
            )
    except anthropic.APIError as exc:
        logger.info("%s: vision call failed after %.2fs.", source, time.perf_counter() - started)
        if qg._is_account_level_error(exc):
            raise qg.AIServiceUnavailableError(
                f"Claude account-level error describing {source}: {exc}"
            ) from exc
        logger.warning("%s: vision call failed, continuing without it. %s", source, exc)
        return None
    logger.info("%s: vision call took %.2fs.", source, time.perf_counter() - started)

    if response.stop_reason in ("refusal", "max_tokens"):
        logger.warning("%s: vision call ended with stop_reason=%s, skipping it.", source, response.stop_reason)
        return None

    text = " ".join(b.text for b in response.content if b.type == "text").strip()
    if not text or text.strip(" .").upper() == "NONE":
        logger.info("%s: no educational content, skipping it.", source)
        return None
    return neutralize_description(text)


@dataclass
class _ImageJob:
    """One kept image moving through OCR and (maybe) vision."""
    ref: ImageRef
    image: Image.Image
    ocr_text: str = ""
    words: int = 0
    non_text_ink: float = 1.0
    ocr_seconds: float = 0.0
    vision_slot: int = 0
    text: str | None = None       # what goes into the section
    how: str | None = None        # "ocr", "vision" or None


def _run_ocr(job: _ImageJob) -> None:
    started = time.perf_counter()
    try:
        job.ocr_text, job.words, job.non_text_ink = ocr_image(job.image)
    except (pytesseract.TesseractError, pytesseract.TesseractNotFoundError, OSError) as exc:
        logger.warning("%s: OCR failed, treating as a figure. %s", job.ref.source, exc)
        job.ocr_text, job.words, job.non_text_ink = "", 0, 1.0
    job.ocr_seconds = time.perf_counter() - started
    logger.info("%s: OCR took %.2fs (%d words).", job.ref.source, job.ocr_seconds, job.words)
    job_progress.image_ocr_done()


def _set_fallback(job: _ImageJob, why: str) -> None:
    """Vision wasn't used or produced nothing: keep the OCR text, if any."""
    if job.ocr_text:
        job.text, job.how = job.ocr_text, "ocr"
        logger.info("%s: OCR fallback (%s; %d words kept).", job.ref.source, why, job.words)
    else:
        logger.info("%s: no text kept (%s; no OCR text).", job.ref.source, why)


def _run_vision(job: _ImageJob, client: anthropic.Anthropic) -> None:
    logger.info(
        "%s: vision call %d/%d (%dx%d, %d OCR words).",
        job.ref.source, job.vision_slot, MAX_VISION_CALLS_PER_FILE, *job.image.size, job.words,
    )
    description = describe_image(client, job.image, job.ref.source)
    if description is None:
        _set_fallback(job, "no description from vision")
    elif job.ref.standalone and job.ocr_text:
        # The upload is just this image: keep any readable text alongside.
        job.text, job.how = f"{job.ocr_text}\n[Figure: {description}]", "vision"
    else:
        job.text, job.how = f"[Figure: {description}]", "vision"
    job_progress.images_done()


def process_sections(sections: list[dict], stats: dict | None = None) -> list[dict]:
    """Resolve each section's parts into the /parse slide shape.

    Input:  [{"slide_number": int, "parts": [str | ImageRef, ...]}, ...]
    Output: [{"slide_number", "text", "figures_described", "ocr_used"}, ...]

    Text parts are joined with newlines exactly as the parsers did before
    images were supported, so sections without usable images are unchanged.
    OCR runs on up to MAX_OCR_WORKERS images at once and vision calls on up
    to MAX_CONCURRENT_AI_CALLS; results are placed in document order. If
    `stats` is given it is filled with counts and timings for logging.

    Raises:
        AIServiceUnavailableError: on an account-level error from a vision
            call; vision calls not yet started are cancelled.
    """
    state = _FileState(hash_counts=Counter(
        _sha256(part.data)
        for section in sections
        for part in section["parts"]
        if isinstance(part, ImageRef)
    ))

    # 1. Filter, in document order.
    jobs_by_part: dict[int, _ImageJob] = {}
    skipped = 0
    for section in sections:
        for part in section["parts"]:
            if not isinstance(part, ImageRef):
                continue
            image = _open_image(part.data)
            reason = _skip_reason(part, image, state)
            if reason:
                skipped += 1
                logger.info("%s: skipped image (%s).", part.source, reason)
            else:
                jobs_by_part[id(part)] = _ImageJob(part, image)
    jobs = list(jobs_by_part.values())

    # Job progress: each kept image is 2 units, its OCR and its resolution
    # (OCR text kept, or the vision description done).
    if jobs:
        job_progress.set_stage("reading_images")
        job_progress.images_found(len(jobs))

    # 2. OCR, concurrently.
    ocr_started = time.perf_counter()
    run_in_order(_run_ocr, jobs, MAX_OCR_WORKERS)
    ocr_wall_seconds = time.perf_counter() - ocr_started

    # 3. Decide OCR vs vision, in document order, so the per-file vision cap
    #    always goes to the first figures in the document.
    vision_jobs: list[_ImageJob] = []
    for job in jobs:
        route, reason = route_image(job.words, job.non_text_ink, job.ref.rendered_page)
        logger.info("%s: %s (%s).", job.ref.source, "OCR" if route == "ocr" else "vision", reason)
        if route == "ocr":
            job.text, job.how = job.ocr_text, "ocr"
        elif len(vision_jobs) >= MAX_VISION_CALLS_PER_FILE:
            _set_fallback(job, f"vision cap of {MAX_VISION_CALLS_PER_FILE} calls per file reached")
        elif _get_client(state) is None:
            _set_fallback(job, "no Claude API key configured")
        else:
            job.vision_slot = len(vision_jobs) + 1
            vision_jobs.append(job)

    job_progress.images_done(len(jobs) - len(vision_jobs))  # resolved without vision

    # 4. Vision calls, concurrently.
    vision_started = time.perf_counter()
    run_in_order(lambda job: _run_vision(job, state.client), vision_jobs, MAX_CONCURRENT_AI_CALLS)
    vision_wall_seconds = time.perf_counter() - vision_started

    # 5. Assemble, in document order.
    slides = []
    for section in sections:
        pieces: list[str] = []
        figures_described = 0
        ocr_used = False
        for part in section["parts"]:
            if isinstance(part, ImageRef):
                job = jobs_by_part.get(id(part))
                if job is None or not job.text:
                    continue
                pieces.append(job.text)
                if job.how == "vision":
                    figures_described += 1
                elif job.how == "ocr":
                    ocr_used = True
            elif part:
                pieces.append(part)
        slides.append({
            "slide_number": section["slide_number"],
            "text": "\n".join(pieces),
            "figures_described": figures_described,
            "ocr_used": ocr_used,
        })

    if stats is not None:
        stats.update(
            images=len(jobs) + skipped,
            images_skipped=skipped,
            images_ocr=sum(job.how == "ocr" for job in jobs),
            vision_calls=len(vision_jobs),
            figures_described=sum(job.how == "vision" for job in jobs),
            ocr_seconds=ocr_wall_seconds,
            vision_seconds=vision_wall_seconds,
        )
    return slides
