"""Extracts per-page text and images from PDF files using PyMuPDF (fitz).

Returns sections for utils.image_understanding.process_sections: each page's
text, then its embedded images. A page with under RENDER_BELOW_WORDS words of
text (e.g. a scanned page or a full-page figure) is instead rendered whole,
which also covers any images on it.

Images are not read here: each ImageRef carries a loader that extracts (or
renders) that one image when process_sections gets to it, so a file's images
are never all in memory at once. Pages render at RENDER_DPI or lower, so the
longest side stays within MAX_OCR_SIDE pixels.

MuPDF keeps decoded images in a process-wide cache (its "store", up to 256 MB
by default) that outlives the document, so every image read would stay in
memory. Each loader empties it as soon as its image is out, and loaders take
turns (PyMuPDF is not thread-safe, and the store is shared).
"""
import hashlib
import threading

import pymupdf as fitz
from PIL import Image

from utils import jobs
from utils.image_understanding import MAX_OCR_SIDE, ImageRef

RENDER_BELOW_WORDS = 15
RENDER_DPI = 150

_mupdf_lock = threading.Lock()


def release_mupdf_cache() -> None:
    """Empty MuPDF's decoded-object cache (it is only reused within one image here)."""
    fitz.TOOLS.store_shrink(100)


def render_zoom(page_rect: fitz.Rect) -> float:
    """Zoom for rendering: RENDER_DPI, lowered so the longest side is at most MAX_OCR_SIDE px."""
    longest_points = max(page_rect.width, page_rect.height) or 1
    return min(RENDER_DPI / 72, MAX_OCR_SIDE / longest_points)


def _page_renderer(file_path: str, page_index: int):
    def load() -> Image.Image:
        with _mupdf_lock:
            try:
                with fitz.open(file_path) as document:
                    page = document[page_index]
                    zoom = render_zoom(page.rect)
                    pixmap = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
                    image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
                    del pixmap, page
            finally:
                release_mupdf_cache()
        return image
    return load


def _image_extractor(file_path: str, xref: int):
    def load() -> bytes:
        with _mupdf_lock:
            try:
                with fitz.open(file_path) as document:
                    extracted = document.extract_image(xref)
            finally:
                release_mupdf_cache()
        if not extracted or not extracted.get("image"):
            raise ValueError("no image data")
        return extracted["image"]
    return load


def _stream_identity(document, xref: int) -> tuple[int, str]:
    """(encoded size, hash) of an image stream, read raw (not decoded), one at a time."""
    raw = document.xref_stream_raw(xref) or b""
    return len(raw), hashlib.sha256(raw).hexdigest()


def _page_plan(page) -> tuple[str, bool, list[tuple[int, int, int, int]]]:
    """(text, rendered whole?, [(image_number, xref, width, height), ...]) for a page.

    A page with under RENDER_BELOW_WORDS words is rendered as one image (its
    embedded images are covered by the render); otherwise each distinct
    embedded image is read on its own.
    """
    text = page.get_text().strip()
    if len(text.split()) < RENDER_BELOW_WORDS:
        return text, True, []
    images, seen_xrefs = [], set()
    for image_number, image_info in enumerate(page.get_images(full=True), start=1):
        xref, width, height = image_info[0], image_info[2], image_info[3]
        if xref not in seen_xrefs:
            seen_xrefs.add(xref)
            images.append((image_number, xref, width, height))
    return text, False, images


def parse_pdf(file_path: str) -> list[dict]:
    """Return a list of {slide_number, parts} dicts, one per page, in order."""
    sections = []

    with _mupdf_lock, fitz.open(file_path) as document:
        # Pre-scan: page text and image lists only (no image is decoded), so
        # the job knows how many images to expect before any page is reported.
        # A rendered page counts as one image, so the count is an upper bound.
        plans = [_page_plan(page) for page in document]
        jobs.images_expected(sum(1 if rendered else len(images) for _text, rendered, images in plans))
        jobs.pages_found(len(document))

        for index, (page, (text, rendered, images)) in enumerate(zip(document, plans), start=1):
            parts: list = [text]

            if rendered:
                zoom = render_zoom(page.rect)
                parts.append(ImageRef(
                    None, source=f"page {index} (rendered)", rendered_page=True,
                    loader=_page_renderer(file_path, index - 1),
                    width=round(page.rect.width * zoom), height=round(page.rect.height * zoom),
                    key=f"page:{index}",
                ))
            else:
                for image_number, xref, width, height in images:
                    nbytes, digest = _stream_identity(document, xref)
                    parts.append(ImageRef(
                        None, source=f"page {index} image {image_number}",
                        loader=_image_extractor(file_path, xref),
                        width=width, height=height, nbytes=nbytes,
                        # Same stored bytes = same picture (e.g. a logo on
                        # every page), whether one xref or separate copies.
                        key=f"pdf:{digest}",
                    ))

            sections.append({"slide_number": index, "parts": parts})
            jobs.page_done()
    release_mupdf_cache()

    return sections
