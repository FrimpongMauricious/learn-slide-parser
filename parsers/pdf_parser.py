"""Extracts per-page text from PDF files using PyMuPDF (fitz)."""
import fitz


def parse_pdf(file_path: str) -> list[dict]:
    """Return a list of {slide_number, text} dicts, one per page, in order."""
    slides = []

    with fitz.open(file_path) as document:
        for index, page in enumerate(document, start=1):
            slides.append({"slide_number": index, "text": page.get_text().strip()})

    return slides
