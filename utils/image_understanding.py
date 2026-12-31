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
import gc
import hashlib
import io
import math
import logging
import os
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Callable

import anthropic
import numpy as np
import pytesseract
from PIL import Image, UnidentifiedImageError

from utils import question_generator as qg
from utils import jobs as job_progress
from utils import memory
from utils.concurrency import MAX_CONCURRENT_AI_CALLS, MAX_OCR_WORKERS, VISION_CONCURRENCY, ai_slot, ocr_slot, run_in_order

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

# Images are read one small batch at a time and shrunk first, so memory stays
# flat however many images a file has.
MAX_OCR_SIDE = 1600              # px, longest side, before OCR
MAX_KEPT_IMAGES_PER_FILE = 40    # images read per file; the rest are skipped (logged)

# Vision limits.
MAX_VISION_CALLS_PER_FILE = 10
MAX_VISION_SIDE = 1280           # px, longest side, sent as JPEG
VISION_JPEG_QUALITY = 80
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
    """An image found in a document, in its place among a section's parts.

    Either `data` (the encoded image, for formats that already hold it in
    memory: PPTX, DOCX, uploads) or a `loader` that produces it on demand
    (PDF images and rendered pages), so a file's images are never all in
    memory at once. A loader returns encoded bytes or a PIL image. Loader refs
    give their size up front (width, height, nbytes) and a `key` that is the
    same for repeats of the same image, for the decorative-image filters.
    """
    data: bytes | None
    source: str                   # for logs, e.g. "page 3 image 2"
    standalone: bool = False      # the uploaded file itself is this image
    rendered_page: bool = False   # a whole PDF page rendered to an image (e.g. a scan)
    loader: Callable[[], "bytes | Image.Image"] | None = None
    width: int | None = None
    height: int | None = None
    nbytes: int | None = None     # None: no byte-size filter (e.g. rendered pages)
    key: str | None = None


@dataclass
class _FileState:
    """Per-file counters shared across all sections."""
    hash_counts: Counter
    client: anthropic.Anthropic | None = None
    client_unavailable: bool = False


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _key(ref: ImageRef) -> str:
    return ref.key or _sha256(ref.data)


def _measure(ref: ImageRef) -> bool:
    """Fills width/height/nbytes from the encoded header (no decode). False if unreadable."""
    if ref.data is None:
        return True  # loader refs come with their size
    ref.nbytes = len(ref.data)
    try:
        with Image.open(io.BytesIO(ref.data)) as image:  # reads the header only
            ref.width, ref.height = image.size
    except (UnidentifiedImageError, OSError, ValueError):
        return False
    return True


def _skip_reason(ref: ImageRef, state: _FileState) -> str | None:
    """Why this image should be skipped as tiny/decorative, or None to keep it.

    Uses only sizes known without decoding the image.
    """
    if not _measure(ref):
        return "unreadable image format"
    if ref.standalone:
        return None  # the user uploaded this image on purpose
    if ref.nbytes is not None and ref.nbytes < MIN_IMAGE_BYTES:
        return f"under {MIN_IMAGE_BYTES // 1024} KB ({ref.nbytes} bytes)"
    if ref.width is not None and (ref.width < MIN_IMAGE_SIDE or ref.height < MIN_IMAGE_SIDE):
        return f"smaller than {MIN_IMAGE_SIDE}x{MIN_IMAGE_SIDE} px ({ref.width}x{ref.height})"
    repeats = state.hash_counts[_key(ref)]
    if repeats >= MIN_REPEATS_FOR_LOGO:
        return f"repeated {repeats} times in the file (logo/decoration)"
    return None


def load_image(ref: ImageRef, max_side: int = MAX_OCR_SIDE) -> Image.Image | None:
    """Decodes one image, shrunk so its longest side is at most max_side. None if unreadable.

    JPEGs are decoded directly at a reduced scale (draft mode), so a large
    photo never exists in memory at full size.
    """
    try:
        source = ref.loader() if ref.loader is not None else ref.data
        if isinstance(source, Image.Image):
            image = source
        else:
            image = Image.open(io.BytesIO(source))
            if image.format == "JPEG" and max(image.size) > max_side:
                # Ask for the target size at the image's own aspect ratio: the
                # decoder then picks the smallest 1/2, 1/4 or 1/8 scale that
                # still covers it.
                factor = max_side / max(image.size)
                image.draft("RGB", (math.ceil(image.width * factor), math.ceil(image.height * factor)))
            del source
        image.load()
    except (UnidentifiedImageError, OSError, ValueError, RuntimeError) as exc:
        logger.info("%s: unreadable image (%s).", ref.source, exc)
        return None
    if max(image.size) > max_side:
        image.thumbnail((max_side, max_side))
    return image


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
    """JPEG bytes (quality VISION_JPEG_QUALITY), longest side at most MAX_VISION_SIDE px."""
    prepared = _to_rgb(image)
    if prepared is image:
        prepared = image.copy()
    if prepared.mode != "RGB":
        prepared = prepared.convert("RGB")
    prepared.thumbnail((MAX_VISION_SIDE, MAX_VISION_SIDE))
    buffer = io.BytesIO()
    prepared.save(buffer, format="JPEG", quality=VISION_JPEG_QUALITY)
    prepared.close()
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
    jpeg = _prepare_for_vision(image)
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
                                "media_type": "image/jpeg",
                                "data": base64.standard_b64encode(jpeg).decode("ascii"),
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
    image: Image.Image | None = None  # only while its batch is being read
    ocr_text: str = ""
    words: int = 0
    non_text_ink: float = 1.0
    ocr_seconds: float = 0.0
    vision_slot: int = 0
    text: str | None = None       # what goes into the section
    how: str | None = None        # "ocr", "vision" or None


def _load_and_ocr(job: _ImageJob) -> None:
    memory.check(f"before {job.ref.source}")
    job.image = load_image(job.ref)
    if job.image is None:
        job.how = "unreadable"
        job_progress.image_ocr_done()
        return
    _run_ocr(job)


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


def _free(job: _ImageJob) -> None:
    if job.image is not None:
        job.image.close()
        job.image = None


def process_sections(sections: list[dict], stats: dict | None = None) -> list[dict]:
    """Resolve each section's parts into the /parse slide shape.

    Input:  [{"slide_number": int, "parts": [str | ImageRef, ...]}, ...]
    Output: [{"slide_number", "text", "figures_described", "ocr_used"}, ...]

    Text parts are joined with newlines exactly as the parsers did before
    images were supported, so sections without usable images are unchanged.

    Images are streamed: after a filter that needs no decoding, they are read
    in document order, a batch of max(OCR_CONCURRENCY, VISION_CONCURRENCY) at
    a time: decode (shrunk to MAX_OCR_SIDE), OCR, route, describe (vision),
    then only the text is kept and the images are freed before the next
    batch. At most MAX_KEPT_IMAGES_PER_FILE images are read. If `stats` is
    given it is filled with counts and timings for logging.

    Raises:
        AIServiceUnavailableError: on an account-level error from a vision
            call; vision calls not yet started are cancelled.
        memory.FileTooComplex: when memory use goes over memory.MAX_RSS_MB.
    """
    refs = [part for section in sections for part in section["parts"] if isinstance(part, ImageRef)]
    for ref in refs:
        if ref.data is not None and ref.key is None:
            ref.key = _sha256(ref.data)
    state = _FileState(hash_counts=Counter(_key(ref) for ref in refs))

    # 1. Filter, in document order, from sizes known without decoding.
    jobs_by_part: dict[int, _ImageJob] = {}
    skipped = over_cap = 0
    for ref in refs:
        reason = _skip_reason(ref, state)
        if reason:
            skipped += 1
            logger.info("%s: skipped image (%s).", ref.source, reason)
        elif len(jobs_by_part) >= MAX_KEPT_IMAGES_PER_FILE:
            over_cap += 1
        else:
            jobs_by_part[id(ref)] = _ImageJob(ref)
    if over_cap:
        logger.info(
            "Image limit of %d per file reached: %d more image(s) not read.", MAX_KEPT_IMAGES_PER_FILE, over_cap
        )
    jobs = list(jobs_by_part.values())

    # Job progress: each kept image is 2 units, its OCR and its resolution
    # (OCR text kept, or the vision description done).
    # Always reported, even 0, so a pre-scan count drops to the real number.
    job_progress.images_found(len(jobs))
    if jobs:
        job_progress.set_stage("reading_images")

    # 2. Stream through the images, one batch at a time. The vision cap goes
    #    to the first figures in document order (batches run in order).
    batch_size = max(MAX_OCR_WORKERS, VISION_CONCURRENCY)
    vision_jobs: list[_ImageJob] = []
    ocr_wall_seconds = vision_wall_seconds = 0.0
    try:
        for start in range(0, len(jobs), batch_size):
            batch = jobs[start:start + batch_size]

            ocr_started = time.perf_counter()
            run_in_order(_load_and_ocr, batch, MAX_OCR_WORKERS)
            ocr_wall_seconds += time.perf_counter() - ocr_started

            batch_vision: list[_ImageJob] = []
            for job in batch:
                if job.how == "unreadable":
                    continue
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
                    batch_vision.append(job)
            job_progress.images_done(len(batch) - len(batch_vision))  # resolved without vision

            vision_started = time.perf_counter()
            run_in_order(lambda job: _run_vision(job, state.client), batch_vision, VISION_CONCURRENCY)
            vision_wall_seconds += time.perf_counter() - vision_started

            # Keep only the text: free this batch's images before the next.
            for job in batch:
                _free(job)
            gc.collect()
            memory.release()
            memory.check(f"after image {start + len(batch)}/{len(jobs)}")
    finally:
        for job in jobs:
            _free(job)
        memory.release()  # also when a file fails part-way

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
            images=len(jobs) + skipped + over_cap,
            images_skipped=skipped + over_cap,
            images_ocr=sum(job.how == "ocr" for job in jobs),
            vision_calls=len(vision_jobs),
            figures_described=sum(job.how == "vision" for job in jobs),
            ocr_seconds=ocr_wall_seconds,
            vision_seconds=vision_wall_seconds,
        )
    return slides
