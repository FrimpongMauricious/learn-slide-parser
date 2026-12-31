"""Memory safety for image-heavy files: streaming, shrinking, limits. No real API calls.

The measured run (24 large photos, real Tesseract) is opt-in:
    MEMORY_TEST=1 python -m pytest tests/test_memory.py -k peak -s
"""
import io
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
from unittest.mock import MagicMock

import pymupdf as fitz
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import main
from auth_helpers import auth_headers
from parsers.pdf_parser import parse_pdf, render_zoom
from test_image_understanding import _png, _ref, _section, _vision_response
from utils import image_understanding as iu
from utils import jobs, memory
from utils import question_generator as qg


@pytest.fixture
def vision(monkeypatch):
    mock = MagicMock()
    mock.messages.create.return_value = _vision_response("Light energy becomes chemical energy.")
    monkeypatch.setattr(qg, "get_ai_client", lambda: mock)
    return mock


@pytest.fixture
def figure_ocr(monkeypatch):
    calls = []

    def ocr(image):
        calls.append(image.size)
        return "", 0, 0.8  # a figure: goes to vision

    monkeypatch.setattr(iu, "ocr_image", ocr)
    return calls


def _jpeg(width, height, seed=0) -> bytes:
    image = Image.new("RGB", (width, height), (seed * 37 % 255, 120, 200))
    for x in range(0, width, 97):
        image.paste((x % 255, seed % 255, 50), (x, 0, x + 40, height))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=80)
    return buffer.getvalue()


# --- streaming --------------------------------------------------------------

def test_images_are_decoded_a_batch_at_a_time_and_freed(vision, figure_ocr, monkeypatch):
    live, peak, lock = [0], [0], threading.Lock()
    real_load, real_free = iu.load_image, iu._free

    def load(ref, *args, **kwargs):
        image = real_load(ref, *args, **kwargs)
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        return image

    def free(job):
        if job.image is not None:
            with lock:
                live[0] -= 1
        real_free(job)

    monkeypatch.setattr(iu, "load_image", load)
    monkeypatch.setattr(iu, "_free", free)
    collects = MagicMock()
    monkeypatch.setattr(iu.gc, "collect", collects)

    iu.process_sections([_section(*[_ref(_png(300 + i, seed=i)) for i in range(12)])])

    batch = max(iu.MAX_OCR_WORKERS, iu.VISION_CONCURRENCY)
    assert peak[0] <= batch == 2
    assert live[0] == 0                       # everything freed
    assert collects.call_count == 12 // batch  # gc.collect() after each batch


def test_pdf_images_are_loaded_lazily_one_at_a_time(tmp_path, vision, figure_ocr, monkeypatch):
    pdf = fitz.open()
    for n in range(6):
        page = pdf.new_page()
        page.insert_textbox(fitz.Rect(72, 72, 540, 200), " ".join([f"word{n}"] * 30))
        page.insert_image(fitz.Rect(72, 220, 372, 445), stream=_png(seed=n))
    path = tmp_path / "doc.pdf"
    pdf.save(path)

    sections = parse_pdf(str(path))
    refs = [p for s in sections for p in s["parts"] if isinstance(p, iu.ImageRef)]
    assert len(refs) == 6 and all(r.data is None for r in refs)  # nothing extracted yet

    order = []
    for ref in refs:
        inner = ref.loader
        ref.loader = (lambda inner=inner, source=ref.source: order.append(source) or inner())
    iu.process_sections(sections)
    assert order == [r.source for r in refs]  # each loaded once, in document order


def test_big_jpeg_is_decoded_small_before_ocr(vision, figure_ocr):
    iu.process_sections([_section("Photo", _ref(_jpeg(3000, 2000)))])
    assert figure_ocr == [(1600, 1067)]  # longest side capped at MAX_OCR_SIDE


def test_jpeg_draft_mode_avoids_a_full_size_decode():
    ref = iu.ImageRef(_jpeg(3200, 2400), source="photo")
    image = iu.load_image(ref)
    assert max(image.size) == iu.MAX_OCR_SIDE
    # The decoder works at 1/2 scale (1600x1200), never 3200x2400.
    decoded = []
    real_open = iu.Image.open

    def spy_open(*args, **kwargs):
        image = real_open(*args, **kwargs)
        real_load = image.load
        image.load = lambda: (decoded.append(image.size), real_load())[1]
        return image

    iu.Image.open = spy_open
    try:
        assert iu.load_image(iu.ImageRef(ref.data, source="photo")).size == (1600, 1200)
    finally:
        iu.Image.open = real_open
    assert decoded == [(1600, 1200)]


@pytest.mark.parametrize("size, zoom", [
    ((595, 842), 1600 / 842),        # A4: below 150 dpi so the long side is 1600 px
    ((300, 200), 150 / 72),          # small page: 150 dpi
    ((1191, 1684), 1600 / 1684),     # A2-ish: well below 150 dpi
])
def test_render_dpi_respects_the_cap(size, zoom):
    rect = fitz.Rect(0, 0, *size)
    assert render_zoom(rect) == pytest.approx(zoom)
    assert max(size) * render_zoom(rect) <= iu.MAX_OCR_SIDE + 0.01


def test_vision_gets_a_jpeg_of_at_most_1280_px(vision, figure_ocr):
    iu.process_sections([_section("Photo", _ref(_jpeg(3000, 2000)))])
    block = vision.messages.create.call_args.kwargs["messages"][0]["content"][0]
    import base64
    sent = Image.open(io.BytesIO(base64.b64decode(block["source"]["data"])))
    assert block["source"]["media_type"] == "image/jpeg" and sent.format == "JPEG"
    assert sent.size == (1280, 854)


# --- per-file image cap -----------------------------------------------------

def test_only_40_images_per_file_are_read(vision, figure_ocr, caplog):
    stats = {}
    with caplog.at_level(logging.INFO, logger="utils.image_understanding"):
        iu.process_sections([_section(*[_ref(_png(200 + i, 160, seed=i)) for i in range(45)])], stats)
    assert len(figure_ocr) == iu.MAX_KEPT_IMAGES_PER_FILE == 40
    assert stats["images"] == 45 and stats["images_skipped"] == 5
    assert stats["vision_calls"] == iu.MAX_VISION_CALLS_PER_FILE == 10  # vision cap still applies
    assert any("Image limit of 40 per file reached: 5 more image(s) not read." in r.getMessage()
               for r in caplog.records)


# --- configuration ------------------------------------------------------------

def test_concurrency_limits_come_from_the_environment():
    env = {**os.environ, "OCR_CONCURRENCY": "3", "VISION_CONCURRENCY": "4"}
    out = subprocess.run(
        [sys.executable, "-c", "from utils import concurrency as c; "
                               "print(c.MAX_OCR_WORKERS, c.VISION_CONCURRENCY, c.MAX_CONCURRENT_AI_CALLS)"],
        capture_output=True, text=True, env=env, cwd=os.path.dirname(os.path.dirname(__file__)), check=True,
    )
    assert out.stdout.split() == ["3", "4", "5"]


def test_dockerfile_sets_the_allocator_and_limits():
    dockerfile = open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "Dockerfile"), encoding="utf-8").read()
    for setting in ("MALLOC_ARENA_MAX=2", "OCR_CONCURRENCY=2", "VISION_CONCURRENCY=2", "MAX_RSS_MB=420"):
        assert setting in dockerfile


# --- file size limit ------------------------------------------------------------

@pytest.mark.parametrize("path", ["/parse", "/parse/jobs"])
def test_files_over_the_size_limit_get_413(path, monkeypatch, tmp_path):
    monkeypatch.setattr(main, "MAX_UPLOAD_MB", 1)
    monkeypatch.setattr(main.tempfile, "mkdtemp", lambda prefix: str(tmp_path / "upload"), raising=True)
    (tmp_path / "upload").mkdir()
    store = jobs.JobStore()
    monkeypatch.setattr(jobs, "store", store)
    big = b"%PDF-1.4\n" + b"0" * (1024 * 1024 + 10)
    response = TestClient(main.app).post(path, files={"file": ("big.pdf", big, "application/pdf")},
                                         headers=auth_headers())
    assert response.status_code == 413
    assert response.json() == {"detail": "This file is larger than 1 MB. Please upload a smaller file.",
                               "code": "FILE_TOO_LARGE"}
    assert store._jobs == {}                  # no job left behind
    assert not (tmp_path / "upload").exists()  # temp copy removed


def test_files_under_the_limit_are_accepted(vision, monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_MB", 1)
    monkeypatch.setattr(iu, "ocr_image", lambda image: ("", 0, 0.8))
    response = TestClient(main.app).post("/parse", files={"file": ("chart.png", _png(), "image/png")},
                                         headers=auth_headers())
    assert response.status_code == 200


# --- memory limit -----------------------------------------------------------------

def test_memory_over_the_limit_fails_cleanly(vision, figure_ocr, monkeypatch):
    monkeypatch.setattr(memory, "MAX_RSS_MB", 1.0)
    response = TestClient(main.app).post("/parse", files={"file": ("chart.png", _png(), "image/png")},
                                         headers=auth_headers())
    assert response.status_code == 422
    assert response.json() == {"detail": "This file is too heavy to read right now. Try again, or try a smaller part of it.",
                               "code": "FILE_TOO_COMPLEX"}


def test_memory_limit_fails_the_job_with_file_too_complex(vision, figure_ocr, monkeypatch):
    monkeypatch.setattr(memory, "MAX_RSS_MB", 1.0)
    store = jobs.JobStore()
    monkeypatch.setattr(jobs, "store", store)
    client = TestClient(main.app)
    job_id = client.post("/parse/jobs", files={"file": ("chart.png", _png(), "image/png")},
                         headers=auth_headers()).json()["job_id"]
    import time
    for _ in range(500):
        body = client.get(f"/jobs/{job_id}", headers=auth_headers()).json()
        if body["status"] != "running":
            break
        time.sleep(0.01)
    assert body["status"] == "failed"
    assert body["error"] == {"code": "FILE_TOO_COMPLEX",
                             "message": "This file is too heavy to read right now. Try again, or try a smaller part of it."}


def test_a_spike_seen_by_the_sampler_fails_the_next_check(monkeypatch):
    monkeypatch.setattr(memory, "MAX_RSS_MB", 420.0)
    monkeypatch.setattr(memory, "rss_mb", lambda: 300.0)
    with memory.track() as tracker:
        memory.check("start")
        tracker.record(450.0)  # e.g. a Tesseract subprocess peak between checks
        with pytest.raises(memory.FileTooComplex):
            memory.check("after image 1/2")
    assert tracker.peak_mb == 450.0


def test_nested_tracking_reuses_the_outer_tracker():
    with memory.track() as outer:
        with memory.track() as inner:
            assert inner is outer


# --- logging --------------------------------------------------------------------

def test_memory_is_logged_per_image_and_peak_per_parse(vision, figure_ocr, caplog):
    with caplog.at_level(logging.DEBUG):
        response = TestClient(main.app).post("/parse", files={"file": ("chart.png", _png(), "image/png")},
                                             headers=auth_headers())
    assert response.status_code == 200
    messages = [r.getMessage() for r in caplog.records]
    assert any(re.match(r"Memory after image 1/1: \d+ MB \(peak \d+ MB\)\.", m) for m in messages)
    assert any(re.search(r"^parse: .*peak memory \d+ MB, 200$", m) for m in messages)


def test_job_end_log_has_its_peak_memory(vision, figure_ocr, caplog, monkeypatch):
    store = jobs.JobStore()
    monkeypatch.setattr(jobs, "store", store)
    threads = []
    real_run = jobs.run
    monkeypatch.setattr(jobs, "run", lambda *a, **k: threads.append(real_run(*a, **k)) or threads[-1])
    with caplog.at_level(logging.DEBUG, logger="utils.jobs"):
        TestClient(main.app).post("/parse/jobs", files={"file": ("chart.png", _png(), "image/png")},
                                  headers=auth_headers())
        threads[0].join(10)
    messages = [r.getMessage() for r in caplog.records if r.name == "utils.jobs"]
    assert any(re.match(r"Job \w+ done in [\d.]+s, peak memory \d+ MB\.$", m) for m in messages)
    assert any(re.match(r"Job \w+: memory \d+ MB at stage reading_images", m) for m in messages)


# --- memory is released between images ------------------------------------------

def _photo_page_pdf(path, pages=20, size=(1200, 1600)) -> str:
    """One full-page photo per page and no text (phone photos of a printed
    paper), so every page takes the rendered-page path. Stored Flate RGB."""
    w, h = size
    pdf = fitz.open()
    for n in range(pages):
        image = Image.linear_gradient("L").resize((w, h)).convert("RGB")
        image.paste((n * 11 % 255, 90, 160), (0, n * 40, w, n * 40 + 30))  # each photo is distinct
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        page = pdf.new_page()
        page.insert_image(page.rect, stream=buffer.getvalue())
    pdf.save(path, deflate=True)
    pdf.close()
    return path


def test_memory_stays_flat_across_photo_pages(tmp_path, monkeypatch):
    """Regression: MuPDF's process-wide store kept every decoded page image
    (~5.5 MB each here), so RSS climbed per image until FILE_TOO_COMPLEX."""
    monkeypatch.setattr(iu, "ocr_image", lambda image: (" ".join(["word"] * 100), 100, 0.1))
    after, lock, real = [], threading.Lock(), iu._load_and_ocr

    def load_and_ocr(job):
        real(job)
        with lock:
            after.append(memory.rss_mb())

    monkeypatch.setattr(iu, "_load_and_ocr", load_and_ocr)
    sections = parse_pdf(_photo_page_pdf(str(tmp_path / "photos.pdf")))
    slides = iu.process_sections(sections)

    assert len(after) == 20 and all(s["ocr_used"] for s in slides)
    assert after[19] - after[1] <= 60, [round(v) for v in after]


def test_pdf_loaders_empty_the_mupdf_store(tmp_path, monkeypatch):
    from parsers import pdf_parser
    shrinks = []
    monkeypatch.setattr(pdf_parser.fitz.TOOLS, "store_shrink", lambda pct: shrinks.append(pct))
    sections = parse_pdf(_photo_page_pdf(str(tmp_path / "photos.pdf"), pages=3, size=(300, 400)))
    shrinks.clear()
    for ref in (p for s in sections for p in s["parts"] if isinstance(p, iu.ImageRef)):
        ref.loader()
    assert shrinks == [100, 100, 100]  # once per image read


def test_release_trims_the_heap_when_glibc_is_there(monkeypatch):
    calls = []
    monkeypatch.setattr(memory, "_malloc_trim", lambda pad: calls.append(pad) or 1)
    memory.release()
    assert calls == [0]
    monkeypatch.setattr(memory, "_malloc_trim", None)
    memory.release()  # no-op off glibc


def test_images_are_trimmed_after_each_batch(vision, figure_ocr, monkeypatch):
    releases = MagicMock()
    monkeypatch.setattr(memory, "release", releases)
    iu.process_sections([_section(*[_ref(_png(300 + i, seed=i)) for i in range(4)])])
    assert releases.call_count == 4 // 2 + 1  # each batch, and once at the end


def test_startup_logs_the_baseline_memory(caplog):
    with caplog.at_level(logging.INFO, logger="main"):
        with TestClient(main.app):
            pass
    assert any(re.match(r"Startup memory: \d+ MB RSS \(memory limit for files \d+ MB\)\.$", r.getMessage())
               for r in caplog.records)


# --- measured run (opt-in) ----------------------------------------------------------

@pytest.mark.skipif(os.getenv("MEMORY_TEST") != "1", reason="set MEMORY_TEST=1 (needs Tesseract, ~20 s)")
def test_peak_memory_for_24_large_photos(tmp_path, monkeypatch):
    import memory_probe
    if shutil.which(iu.TESSERACT_CMD) is None and not os.path.exists(iu.TESSERACT_CMD):
        pytest.skip("Tesseract not installed")
    path = memory_probe.build_pdf(str(tmp_path / "photos.pdf"))
    result = memory_probe.measure(path)
    print(f"\nPDF {os.path.getsize(path) / 2**20:.1f} MB: baseline {result['baseline_mb']:.0f} MB, "
          f"peak {result['peak_mb']:.0f} MB, {result['seconds']:.1f}s, stats {result['stats']}")
    assert result["stats"]["images"] == 24
    # The work itself must stay well inside a 512 MB instance.
    assert result["peak_mb"] - result["baseline_mb"] < 170
