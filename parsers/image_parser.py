"""Wraps a standalone PNG/JPG upload as a single section.

utils.image_understanding.process_sections reads it: OCR text for a page of
text, otherwise a Claude description (falling back to the OCR text).
"""
from utils import jobs
from utils.image_understanding import ImageRef


def parse_image(file_path: str) -> list[dict]:
    """Return a single-item list of {slide_number, parts} for the whole image."""
    with open(file_path, "rb") as image_file:
        data = image_file.read()
    jobs.images_expected(1)
    jobs.pages_found(1)
    jobs.page_done()
    return [{"slide_number": 1, "parts": [ImageRef(data, source="uploaded image", standalone=True)]}]
