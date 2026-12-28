"""Extracts per-page text and images from PDF files using PyMuPDF (fitz).

Returns sections for utils.image_understanding.process_sections: each page's
text, then its embedded images. A page with under RENDER_BELOW_WORDS words of
text (e.g. a scanned page or a full-page figure) is instead rendered whole at
RENDER_DPI, which also covers any images on it.
"""
import pymupdf as fitz

from utils import jobs
from utils.image_understanding import ImageRef

RENDER_BELOW_WORDS = 15
RENDER_DPI = 150


def parse_pdf(file_path: str) -> list[dict]:
    """Return a list of {slide_number, parts} dicts, one per page, in order."""
    sections = []

    with fitz.open(file_path) as document:
        jobs.pages_found(len(document))
        for index, page in enumerate(document, start=1):
            text = page.get_text().strip()
            parts: list = [text]

            if len(text.split()) < RENDER_BELOW_WORDS:
                pixmap = page.get_pixmap(dpi=RENDER_DPI)
                parts.append(ImageRef(
                    pixmap.tobytes("png"), source=f"page {index} (rendered)", rendered_page=True
                ))
            else:
                seen_xrefs = set()
                for image_number, image_info in enumerate(page.get_images(full=True), start=1):
                    xref = image_info[0]
                    if xref in seen_xrefs:
                        continue
                    seen_xrefs.add(xref)
                    extracted = document.extract_image(xref)
                    if extracted and extracted.get("image"):
                        parts.append(ImageRef(extracted["image"], source=f"page {index} image {image_number}"))

            sections.append({"slide_number": index, "parts": parts})
            jobs.page_done()

    return sections
