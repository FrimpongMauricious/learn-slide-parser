"""Peak memory of parsing an image-heavy PDF (real Tesseract, mocked vision).

Run: python tests/memory_probe.py   (prints peak RSS of this process + its
Tesseract subprocesses). Also used by tests/test_memory.py.
"""
import io
import os
import sys
import threading
import time
from unittest.mock import MagicMock

import numpy as np
import psutil
import pymupdf as fitz
from PIL import Image, ImageDraw

PHOTO_SIZE = (3000, 2000)


def _photo(seed: int) -> bytes:
    """A smooth, photo-like 3000x2000 JPEG (gradients and shapes, little noise)."""
    rng = np.random.default_rng(seed)
    w, h = PHOTO_SIZE
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    channels = [(np.sin(x * rng.uniform(2, 8) + y * rng.uniform(2, 8) + c) * 0.5 + 0.5) * 255 for c in range(3)]
    image = Image.fromarray(np.stack(channels, axis=-1).astype(np.uint8), "RGB")
    draw = ImageDraw.Draw(image)
    for _ in range(12):
        x0, y0 = int(rng.integers(0, w - 400)), int(rng.integers(0, h - 400))
        draw.ellipse([x0, y0, x0 + int(rng.integers(100, 400)), y0 + int(rng.integers(100, 400))],
                     fill=tuple(int(v) for v in rng.integers(0, 255, 3)))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=75)
    return buffer.getvalue()


def build_pdf(path: str, captioned: int = 20, photo_only: int = 4) -> str:
    """captioned pages: a 30-word caption + a full-width photo (embedded image path);
    photo-only pages: just a full-page photo (rendered-page path)."""
    pdf = fitz.open()
    for n in range(captioned + photo_only):
        page = pdf.new_page()
        if n < captioned:
            page.insert_textbox(fitz.Rect(40, 30, 555, 110), " ".join([f"caption{n}"] * 30))
            page.insert_image(fitz.Rect(40, 120, 555, 463), stream=_photo(n))
        else:
            page.insert_image(page.rect, stream=_photo(n))
    pdf.save(path, deflate=True)
    pdf.close()
    return path


class PeakSampler:
    """Samples RSS of this process and its children every `interval` seconds."""

    def __init__(self, interval: float = 0.02):
        self.interval, self.peak, self._stop = interval, 0, threading.Event()
        self.process = psutil.Process()

    def tree_rss(self) -> int:
        total = self.process.memory_info().rss
        for child in self.process.children(recursive=True):
            try:
                total += child.memory_info().rss
            except psutil.Error:
                pass
        return total

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.tree_rss())
            time.sleep(self.interval)

    def __enter__(self):
        self.baseline = self.tree_rss()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self.thread.join()


def measure(path: str) -> dict:
    from parsers.pdf_parser import parse_pdf
    from utils import image_understanding as iu
    from utils import question_generator as qg

    block = MagicMock(type="text", text="Light energy is converted into chemical energy.")
    vision = MagicMock()
    vision.messages.create.return_value = MagicMock(stop_reason="end_turn", content=[block])
    qg.get_ai_client = lambda: vision

    stats: dict = {}
    started = time.perf_counter()
    with PeakSampler() as sampler:
        slides = iu.process_sections(parse_pdf(path), stats)
    return {
        "baseline_mb": sampler.baseline / 2**20,
        "peak_mb": sampler.peak / 2**20,
        "seconds": time.perf_counter() - started,
        "pages": len(slides),
        "stats": stats,
        "vision_calls": vision.messages.create.call_count,
    }


if __name__ == "__main__":
    sys.path.insert(0, os.getcwd())
    out = sys.argv[1] if len(sys.argv) > 1 else "memory_probe.pdf"
    if not os.path.exists(out):
        build_pdf(out)
    print(f"PDF: {os.path.getsize(out) / 2**20:.1f} MB")
    result = measure(out)
    print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in result.items() if k != "stats"})
    print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in result["stats"].items()})
