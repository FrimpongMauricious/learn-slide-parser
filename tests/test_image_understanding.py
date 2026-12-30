"""Mocked tests for image extraction and understanding. No real API calls."""
import base64
import io
import json
import random
import re
import threading
import time
from unittest.mock import MagicMock

import anthropic
import docx
import pymupdf as fitz
import httpx2
import pytest
from docx.shared import Inches
from fastapi.testclient import TestClient

from auth_helpers import auth_headers
from PIL import Image

import main
from parsers.docx_parser import parse_docx
from parsers.pdf_parser import parse_pdf
from utils import image_understanding as iu
from utils import question_generator as qg

REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


def _png(width=400, height=300, seed=0) -> bytes:
    """Random-noise PNG: incompressible (well over 5 KB) and unique per seed."""
    rng = random.Random(seed)
    image = Image.frombytes("RGB", (width, height), bytes(rng.getrandbits(8) for _ in range(width * height * 3)))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _blank_png(width=400, height=400) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), "white").save(buffer, format="PNG")
    return buffer.getvalue()  # a few hundred bytes


def _vision_response(text):
    block = MagicMock()
    block.type = "text"
    block.text = text
    response = MagicMock()
    response.stop_reason = "end_turn"
    response.content = [block]
    return response


@pytest.fixture
def client(monkeypatch):
    """Mocked Claude client returned by get_ai_client."""
    mock = MagicMock()
    mock.messages.create.return_value = _vision_response("Processes move from Ready to Running when dispatched.")
    monkeypatch.setattr(qg, "get_ai_client", lambda: mock)
    return mock


@pytest.fixture
def diagram_ocr(monkeypatch):
    """OCR that finds no text and lots of non-text ink: a pure diagram."""
    ocr = MagicMock(return_value=("", 0, 0.8))
    monkeypatch.setattr(iu, "ocr_image", ocr)
    return ocr


def _sent_width(kwargs) -> int:
    """Width of the image in a vision request (tests use width to identify images)."""
    data = kwargs["messages"][0]["content"][0]["source"]["data"]
    return Image.open(io.BytesIO(base64.b64decode(data))).size[0]


class InFlight:
    """Counts concurrent calls to fn, with an optional per-call delay."""

    def __init__(self, fn, delay=lambda *a, **k: 0.0):
        self.fn, self.delay = fn, delay
        self.current = self.peak = self.calls = 0
        self.lock = threading.Lock()

    def __call__(self, *args, **kwargs):
        with self.lock:
            self.calls += 1
            self.current += 1
            self.peak = max(self.peak, self.current)
        try:
            time.sleep(self.delay(*args, **kwargs))
            return self.fn(*args, **kwargs)
        finally:
            with self.lock:
                self.current -= 1


def _section(*parts, number=1):
    return {"slide_number": number, "parts": list(parts)}


def _ref(data, source="test image"):
    return iu.ImageRef(data, source=source)


# --- decorative images ---------------------------------------------------

def test_decorative_images_are_skipped_without_ocr_or_vision(client, diagram_ocr, caplog):
    logo = _png(seed=99)
    sections = [
        _section("Intro", _ref(_png(100, 100, seed=1), "tiny"), _ref(_blank_png(), "small file"), _ref(logo, "logo 1")),
        _section("More", _ref(logo, "logo 2"), number=2),
        _section("End", _ref(logo, "logo 3"), number=3),
    ]

    with caplog.at_level("INFO", logger="utils.image_understanding"):
        slides = iu.process_sections(sections)

    assert [s["text"] for s in slides] == ["Intro", "More", "End"]
    assert all(s["figures_described"] == 0 and s["ocr_used"] is False for s in slides)
    diagram_ocr.assert_not_called()
    client.messages.create.assert_not_called()
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "tiny: skipped image (smaller than 150x150 px" in messages
    assert "small file: skipped image (under 2 KB" in messages
    assert "logo 1: skipped image (repeated 3 times in the file" in messages


def _png_between_2_and_5_kb() -> bytes:
    """A clean flat-colour 400x400 PNG padded with a text chunk to ~3 KB."""
    from PIL.PngImagePlugin import PngInfo
    info = PngInfo()
    info.add_text("padding", "x" * 2600)
    buffer = io.BytesIO()
    Image.new("RGB", (400, 400), "#dbeafe").save(buffer, format="PNG", pnginfo=info)
    return buffer.getvalue()


def test_small_but_clean_diagram_between_2_and_5_kb_is_kept(client, diagram_ocr):
    data = _png_between_2_and_5_kb()
    assert 2 * 1024 <= len(data) < 5 * 1024

    slides = iu.process_sections([_section(_ref(data))])

    assert slides[0]["figures_described"] == 1
    client.messages.create.assert_called_once()


def test_image_used_twice_is_not_treated_as_a_logo(client, diagram_ocr):
    picture = _png(seed=5)
    slides = iu.process_sections([_section(_ref(picture)), _section(_ref(picture), number=2)])
    assert [s["figures_described"] for s in slides] == [1, 1]


# --- OCR vs vision -------------------------------------------------------

def test_text_page_image_uses_ocr_and_no_vision_call(client, monkeypatch):
    ocr_text = " ".join(["paging"] * 85)
    monkeypatch.setattr(iu, "ocr_image", MagicMock(return_value=(ocr_text, 85, 0.05)))

    slides = iu.process_sections([_section("Heading", _ref(_png()))])

    assert slides[0]["text"] == f"Heading\n{ocr_text}"
    assert slides[0]["ocr_used"] is True
    assert slides[0]["figures_described"] == 0
    client.messages.create.assert_not_called()


def test_embedded_image_under_80_words_goes_to_vision(client, monkeypatch):
    monkeypatch.setattr(iu, "ocr_image", MagicMock(return_value=("label " * 50, 50, 0.6)))
    slides = iu.process_sections([_section(_ref(_png()))])
    assert slides[0]["figures_described"] == 1
    assert slides[0]["ocr_used"] is False


def test_diagram_uses_vision_with_resized_image(client, diagram_ocr, caplog):
    with caplog.at_level("INFO", logger="utils.image_understanding"):
        slides = iu.process_sections([_section("Process states", _ref(_png(2000, 1200), "slide 1 picture 1"))])

    assert slides[0]["text"] == "Process states\n[Figure: Processes move from Ready to Running when dispatched.]"
    assert slides[0]["figures_described"] == 1
    assert slides[0]["ocr_used"] is False

    kwargs = client.messages.create.call_args.kwargs
    assert kwargs["model"] == qg.MODEL == "claude-haiku-5-5"
    image_block = kwargs["messages"][0]["content"][0]
    assert image_block["source"]["media_type"] == "image/jpeg"
    sent = Image.open(io.BytesIO(base64.b64decode(image_block["source"]["data"])))
    assert sent.format == "JPEG"
    assert max(sent.size) == iu.MAX_VISION_SIDE == 1280
    assert sent.size == (1280, 768)
    assert any("slide 1 picture 1: vision call 1/10" in r.getMessage() for r in caplog.records)


def test_none_description_is_skipped(client, diagram_ocr):
    client.messages.create.return_value = _vision_response("NONE")
    slides = iu.process_sections([_section("Text", _ref(_png()))])
    assert slides[0]["text"] == "Text"
    assert slides[0]["figures_described"] == 0


# --- failures --------------------------------------------------------------

def test_vision_failure_is_logged_and_processing_continues(client, diagram_ocr, caplog):
    def side_effect(**kwargs):  # img A is 400 px wide, img B 500 px
        if _sent_width(kwargs) == 400:
            raise anthropic.APIConnectionError(request=REQUEST)
        return _vision_response("SJF has the lowest average waiting time.")

    client.messages.create.side_effect = side_effect

    with caplog.at_level("WARNING", logger="utils.image_understanding"):
        slides = iu.process_sections([_section("Charts", _ref(_png(400, seed=1), "img A"), _ref(_png(500, seed=2), "img B"))])

    assert slides[0]["text"] == "Charts\n[Figure: SJF has the lowest average waiting time.]"
    assert slides[0]["figures_described"] == 1
    assert any("img A: vision call failed" in r.getMessage() for r in caplog.records)


def test_account_level_vision_error_raises(client, diagram_ocr):
    body = {"type": "error", "error": {"type": "not_found_error", "message": "model: claude-nope"}}
    client.messages.create.side_effect = anthropic.NotFoundError(
        "model: claude-nope", response=httpx2.Response(404, request=REQUEST, json=body), body=body
    )
    with pytest.raises(qg.AIServiceUnavailableError):
        iu.process_sections([_section(_ref(_png()))])


def test_parse_returns_503_on_account_level_vision_error(client, diagram_ocr):
    body = {"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}}
    client.messages.create.side_effect = anthropic.AuthenticationError(
        "invalid x-api-key", response=httpx2.Response(401, request=REQUEST, json=body), body=body
    )
    response = TestClient(main.app).post("/parse", files={"file": ("chart.png", _png(), "image/png")}, headers=auth_headers())
    assert response.status_code == 503
    assert response.json() == {"detail": "AI question generation is temporarily unavailable.", "code": "AI_UNAVAILABLE"}


def test_vision_is_capped_at_10_calls_per_file(client, diagram_ocr, caplog):
    sections = [_section(*[_ref(_png(seed=i), f"img {i}") for i in range(1, 13)])]

    with caplog.at_level("INFO", logger="utils.image_understanding"):
        slides = iu.process_sections(sections)

    assert client.messages.create.call_count == iu.MAX_VISION_CALLS_PER_FILE == 10
    assert slides[0]["figures_described"] == 10
    capped = [r.getMessage() for r in caplog.records if "vision cap of 10 calls per file reached" in r.getMessage()]
    assert capped == ["img 11: no text kept (vision cap of 10 calls per file reached; no OCR text).",
                      "img 12: no text kept (vision cap of 10 calls per file reached; no OCR text)."]


# --- parsers and /parse ---------------------------------------------------

def test_docx_images_stay_in_document_order_within_their_section(tmp_path, client, diagram_ocr):
    picture = tmp_path / "p.png"
    picture.write_bytes(_png(seed=3))
    document = docx.Document()
    document.add_heading("Scheduling", level=1)
    document.add_paragraph("Before the picture.")
    document.add_picture(str(picture), width=Inches(3))
    document.add_paragraph("After the picture.")
    document.add_heading("Next topic", level=1)
    document.add_paragraph("No pictures here.")
    path = tmp_path / "doc.docx"
    document.save(path)

    slides = iu.process_sections(parse_docx(str(path)))

    assert [s["text"] for s in slides] == [
        "Scheduling\nBefore the picture.\n[Figure: Processes move from Ready to Running when dispatched.]\nAfter the picture.",
        "Next topic\nNo pictures here.",
    ]
    assert [s["figures_described"] for s in slides] == [1, 0]


def test_pdf_low_text_page_is_rendered_and_text_page_images_extracted(tmp_path):
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), " ".join(["word"] * 30))
    page.insert_image(fitz.Rect(72, 100, 372, 325), stream=_png(seed=4))
    pdf.new_page().insert_text((72, 72), "Figure only")
    path = tmp_path / "doc.pdf"
    pdf.save(path)

    sections = parse_pdf(str(path))

    page1_images = [p for p in sections[0]["parts"] if isinstance(p, iu.ImageRef)]
    page2_images = [p for p in sections[1]["parts"] if isinstance(p, iu.ImageRef)]
    assert [i.source for i in page1_images] == ["page 1 image 1"]
    assert [i.source for i in page2_images] == ["page 2 (rendered)"]
    # Nothing is read until process_sections asks: no bytes held, just a loader.
    assert page2_images[0].data is None and page2_images[0].loader is not None
    assert page1_images[0].data is None and page1_images[0].width == 400
    # A4 (595x842 pt) renders below 150 dpi so the longest side is MAX_OCR_SIDE.
    width, height = iu.load_image(page2_images[0]).size
    assert height == iu.MAX_OCR_SIDE == 1600 and width in (1130, 1131)
    assert iu.load_image(page1_images[0]).size == (400, 300)


def test_parse_response_keeps_fields_and_adds_image_fields(tmp_path, monkeypatch):
    monkeypatch.setattr(qg, "get_ai_client", MagicMock(side_effect=AssertionError("no API call expected")))
    document = docx.Document()
    document.add_heading("Topic", level=1)
    document.add_paragraph("Plain text only.")
    path = tmp_path / "plain.docx"
    document.save(path)

    with open(path, "rb") as f:
        response = TestClient(main.app).post("/parse", files={"file": ("plain.docx", f.read())}, headers=auth_headers())

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"filename", "file_type", "slide_count", "slides"}
    assert body["slides"] == [
        {"slide_number": 1, "text": "Topic\nPlain text only.", "figures_described": 0, "ocr_used": False}
    ]


# --- neutral description openings ---------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ('The diagram titled "Process State Transitions" shows five process states linked by arrows. '
     "A process moves from New to Ready when it is admitted.",
     "Process State Transitions: five process states linked by arrows. "
     "A process moves from New to Ready when it is admitted."),
    ("The bar chart compares average waiting time for four scheduling algorithms.",
     "Comparison of average waiting time for four scheduling algorithms."),
    ("The image shows that SJF minimises average waiting time.",
     "SJF minimises average waiting time."),
    ("This figure illustrates how paging maps pages to frames.",
     "How paging maps pages to frames."),
    ("The flowchart titled Login Process outlines the steps to authenticate a user.",
     "Login Process: the steps to authenticate a user."),
    ("The diagram titled TCP Handshake shows SYN, SYN-ACK and ACK messages.",
     "TCP Handshake: SYN, SYN-ACK and ACK messages."),
    ("In this diagram, the CPU sends requests to memory.",
     "The CPU sends requests to memory."),
    ("FCFS is slowest. The chart shows that SRTF is fastest.",
     "FCFS is slowest. SRTF is fastest."),
    ("Processes move from Ready to Running.",
     "Processes move from Ready to Running."),
    ("The table has three rows.", "The table has three rows."),  # no listed verb: unchanged
])
def test_neutralize_description(raw, expected):
    assert iu.neutralize_description(raw) == expected


def test_vision_descriptions_are_neutralized_before_insertion(client, diagram_ocr):
    client.messages.create.return_value = _vision_response(
        "The diagram shows a process moving from Ready to Running when dispatched."
    )
    slides = iu.process_sections([_section("States", _ref(_png()))])
    assert slides[0]["text"] == "States\n[Figure: A process moving from Ready to Running when dispatched.]"


# --- concurrency -----------------------------------------------------------

def test_vision_calls_run_concurrently_and_results_stay_in_document_order(client, diagram_ocr):
    widths = [300 + 10 * i for i in range(8)]   # identifies each image
    tracker = InFlight(
        lambda **kw: _vision_response(f"Figure {_sent_width(kw)}."),
        delay=lambda **kw: (1000 - _sent_width(kw)) / 5000,   # earlier images answer slower
    )
    client.messages.create.side_effect = tracker
    sections = [
        _section("A", _ref(_png(widths[0], seed=0)), _ref(_png(widths[1], seed=1)), "mid", _ref(_png(widths[2], seed=2))),
        _section(*[_ref(_png(w, seed=i)) for i, w in enumerate(widths[3:], start=3)], number=2),
    ]

    slides = iu.process_sections(sections)

    assert slides[0]["text"] == "A\n[Figure: Figure 300.]\n[Figure: Figure 310.]\nmid\n[Figure: Figure 320.]"
    assert slides[1]["text"] == "\n".join(f"[Figure: Figure {w}.]" for w in widths[3:])
    assert 1 < tracker.peak <= iu.VISION_CONCURRENCY == 2  # VISION_CONCURRENCY default


def test_vision_cap_goes_to_the_first_figures_in_document_order(client, diagram_ocr):
    client.messages.create.side_effect = InFlight(
        lambda **kw: _vision_response(f"Figure {_sent_width(kw)}."), delay=lambda **kw: 0.01
    )
    refs = [_ref(_png(300 + i, 160, seed=i)) for i in range(12)]

    slides = iu.process_sections([_section(*refs)])

    assert slides[0]["text"] == "\n".join(f"[Figure: Figure {300 + i}.]" for i in range(10))


def test_ocr_runs_concurrently_with_at_most_ocr_concurrency_workers(client, monkeypatch):
    tracker = InFlight(lambda image: (f"text {image.size[0]}", 2, 0.9), delay=lambda image: 0.05)
    monkeypatch.setattr(iu, "ocr_image", tracker)

    iu.process_sections([_section(*[_ref(_png(300 + i, seed=i)) for i in range(8)])])

    assert tracker.calls == 8
    assert 1 < tracker.peak <= iu.MAX_OCR_WORKERS == 2  # OCR_CONCURRENCY default


def test_account_level_vision_error_cancels_pending_calls(client, diagram_ocr):
    body = {"type": "error", "error": {"type": "billing_error", "message": "credit balance too low"}}
    billing = anthropic.APIStatusError(
        "credit balance too low", response=httpx2.Response(402, request=REQUEST, json=body), body=body
    )

    def call(**kw):
        if _sent_width(kw) == 300:
            raise billing
        return _vision_response("ok")

    tracker = InFlight(call, delay=lambda **kw: 0.0 if _sent_width(kw) == 300 else 0.3)
    client.messages.create.side_effect = tracker

    sections = [_section(*[_ref(_png(300 + i, seed=i)) for i in range(10)])]

    # AI slots are process-wide: wait until calls left in flight by earlier
    # tests have released theirs, so they can't delay this timed section.
    from utils import concurrency
    held = [concurrency._ai_slots.acquire(timeout=5) for _ in range(concurrency.MAX_CONCURRENT_AI_CALLS)]
    for acquired in held:
        if acquired:
            concurrency._ai_slots.release()

    started = time.perf_counter()
    with pytest.raises(qg.AIServiceUnavailableError):
        iu.process_sections(sections)

    assert time.perf_counter() - started < 0.3   # didn't wait for in-flight calls
    time.sleep(0.4)                              # let in-flight calls drain
    assert tracker.calls <= iu.MAX_CONCURRENT_AI_CALLS   # the other 5 never started


def test_parse_logs_a_summary_line(client, diagram_ocr, caplog):
    with caplog.at_level("INFO", logger="main"):
        response = TestClient(main.app).post("/parse", files={"file": ("chart.png", _png(), "image/png")}, headers=auth_headers())
    assert response.status_code == 200
    summary = [r.getMessage() for r in caplog.records if r.getMessage().startswith("parse:")]
    assert len(summary) == 1
    assert summary[0].startswith("parse: image, 1 sections, 1 images (0 skipped, 0 OCR, 1 vision calls), OCR ")
    assert re.search(r"s total, peak memory \d+ MB, 200$", summary[0]), summary[0]


def test_run_in_order_raises_the_real_error_not_a_cancellation():
    from utils.concurrency import run_in_order

    def fn(i):
        if i == 0:
            time.sleep(0.05)   # the failing call is slower than the items it stops
            raise ValueError("real failure")
        time.sleep(0.1)
        return i

    for _ in range(5):
        with pytest.raises(ValueError, match="real failure"):
            run_in_order(fn, range(20), 2)
    assert run_in_order(lambda i: i * i, range(10), 3) == [i * i for i in range(10)]


# --- routing and OCR fallback (scanned PDFs) ------------------------------

def _scan_ocr(monkeypatch, by_width):
    """OCR mock: by_width maps image width -> (text, words, non_text_ink)."""
    ocr = MagicMock(side_effect=lambda image: by_width[image.size[0]])
    monkeypatch.setattr(iu, "ocr_image", ocr)
    return ocr


def _page(width, n, rendered=True):
    return _ref_obj(_png(width, 300, seed=width), f"page {n} (rendered)" if rendered else f"page {n} image 1", rendered)


def _ref_obj(data, source, rendered):
    return iu.ImageRef(data, source=source, rendered_page=rendered)


@pytest.mark.parametrize("words, ink, rendered, expected", [
    (180, 0.20, True, ("ocr", "180 words")),
    (150, 0.85, True, ("ocr", "150 words")),     # noisy scan: high ink ignored at 80+ words
    (150, 0.85, False, ("ocr", "150 words")),
    (80, 0.99, False, ("ocr", "80 words")),
    (79, 0.10, False, ("ocr", "79 words, 10% non-text ink, text image")),
    (40, 0.34, False, ("ocr", "40 words, 34% non-text ink, text image")),
    (40, 0.35, False, ("vision", "40 words, 35% non-text ink")),   # 35% is not "under 35%"
    (39, 0.05, False, ("vision", "39 words, 5% non-text ink")),
    (60, 0.50, False, ("vision", "60 words, 50% non-text ink")),
    (22, 0.71, False, ("vision", "22 words, 71% non-text ink")),
    (22, 0.71, True, ("vision", "22 words, 71% non-text ink")),     # rendered page that looks like a diagram
    (30, 0.40, True, ("ocr", "30 words, 40% non-text ink, scanned page")),
    (30, 0.60, True, ("ocr", "30 words, 60% non-text ink, scanned page")),  # 60% is not "above 60%"
    (0, 0.10, True, ("vision", "no OCR text, 10% non-text ink")),
])
def test_route_image(words, ink, rendered, expected):
    assert iu.route_image(words, ink, rendered) == expected


def test_text_heavy_noisy_scan_routes_to_ocr_not_vision(client, monkeypatch, caplog):
    scan_text = "Deadlock requires mutual exclusion, hold and wait, no preemption and circular wait. " * 12
    _scan_ocr(monkeypatch, {400: (scan_text, 168, 0.82)})

    with caplog.at_level("INFO", logger="utils.image_understanding"):
        slides = iu.process_sections([_section("", _page(400, 3))])

    assert slides[0]["text"] == scan_text
    assert slides[0]["ocr_used"] is True and slides[0]["figures_described"] == 0
    client.messages.create.assert_not_called()
    assert "page 3 (rendered): OCR (168 words)." in [r.getMessage() for r in caplog.records]


def test_low_word_diagram_routes_to_vision(client, monkeypatch, caplog):
    _scan_ocr(monkeypatch, {400: ("New Ready Running Waiting", 22, 0.71)})
    client.messages.create.return_value = _vision_response("A process moves from Ready to Running when dispatched.")

    with caplog.at_level("INFO", logger="utils.image_understanding"):
        slides = iu.process_sections([_section("States", _page(400, 7, rendered=False))])

    assert slides[0]["text"] == "States\n[Figure: A process moves from Ready to Running when dispatched.]"
    assert slides[0]["figures_described"] == 1
    assert "page 7 image 1: vision (22 words, 71% non-text ink)." in [r.getMessage() for r in caplog.records]


def test_cap_reached_falls_back_to_ocr_text(client, monkeypatch, caplog):
    # 12 low-word diagram-like scan pages: first 10 get vision, 11-12 keep their OCR text.
    by_width = {300 + i: (f"Page {i + 1} notes on paging.", 40, 0.75) for i in range(12)}
    _scan_ocr(monkeypatch, by_width)
    client.messages.create.side_effect = lambda **kw: _vision_response(f"Figure {_sent_width(kw)}.")
    sections = [_section(_page(300 + i, i + 1), number=i + 1) for i in range(12)]

    with caplog.at_level("INFO", logger="utils.image_understanding"):
        slides = iu.process_sections(sections)

    assert client.messages.create.call_count == 10
    assert [s["text"] for s in slides[10:]] == ["Page 11 notes on paging.", "Page 12 notes on paging."]
    assert all(s["ocr_used"] and s["figures_described"] == 0 for s in slides[10:])
    assert all(s["figures_described"] == 1 for s in slides[:10])
    assert ("page 11 (rendered): OCR fallback (vision cap of 10 calls per file reached; 40 words kept)."
            in [r.getMessage() for r in caplog.records])


def test_failed_or_empty_vision_falls_back_to_ocr_text(client, monkeypatch):
    _scan_ocr(monkeypatch, {400: ("Belady anomaly with FIFO.", 5, 0.9), 500: ("Working set model.", 3, 0.9)})

    def call(**kw):
        if _sent_width(kw) == 400:
            raise anthropic.APIConnectionError(request=REQUEST)
        return _vision_response("NONE")

    client.messages.create.side_effect = call

    slides = iu.process_sections([_section(_page(400, 1)), _section(_page(500, 2), number=2)])

    assert [s["text"] for s in slides] == ["Belady anomaly with FIFO.", "Working set model."]
    assert all(s["ocr_used"] for s in slides)


def test_no_api_key_falls_back_to_ocr_text(monkeypatch):
    monkeypatch.setattr(qg, "get_ai_client", MagicMock(side_effect=RuntimeError("ANTHROPIC_API_KEY is not set.")))
    _scan_ocr(monkeypatch, {400: ("Short scanned page.", 3, 0.9)})
    slides = iu.process_sections([_section(_page(400, 1))])
    assert slides[0]["text"] == "Short scanned page."


def test_tesseract_is_limited_to_one_thread():
    import os
    assert os.environ["OMP_THREAD_LIMIT"] == "1"


def test_text_is_rebuilt_from_ocr_data_in_reading_order():
    data = {
        "text":      ["", "Deadlock", "needs", "four", "", "conditions.", "Safe", "state."],
        "conf":      ["-1", "95", "90", "92", "-1", "88", "91", "93"],
        "block_num": [1, 1, 1, 1, 1, 1, 2, 2],
        "par_num":   [1, 1, 1, 1, 1, 1, 1, 1],
        "line_num":  [1, 1, 1, 1, 2, 2, 1, 1],
    }
    assert iu._text_from_ocr_data(data) == "Deadlock needs four\nconditions.\n\nSafe state."


def test_pdf_rendered_pages_are_flagged(tmp_path):
    pdf = fitz.open()
    pdf.new_page().insert_text((72, 72), "Scanned")
    path = tmp_path / "scan.pdf"
    pdf.save(path)
    (ref,) = [p for p in parse_pdf(str(path))[0]["parts"] if isinstance(p, iu.ImageRef)]
    assert ref.rendered_page is True


def test_embedded_text_image_with_40_plus_words_and_little_ink_uses_ocr(client, monkeypatch, caplog):
    paragraph = " ".join(["Thrashing occurs when paging dominates execution."] * 9)  # 54 words
    _scan_ocr(monkeypatch, {400: (paragraph, 54, 0.12)})

    with caplog.at_level("INFO", logger="utils.image_understanding"):
        slides = iu.process_sections([_section("Paging", _page(400, 2, rendered=False))])

    assert slides[0]["text"] == f"Paging\n{paragraph}"
    assert slides[0]["ocr_used"] is True and slides[0]["figures_described"] == 0
    client.messages.create.assert_not_called()
    assert "page 2 image 1: OCR (54 words, 12% non-text ink, text image)." in [r.getMessage() for r in caplog.records]
