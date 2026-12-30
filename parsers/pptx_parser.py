"""Extracts per-slide text and pictures from PPTX files using python-pptx.

Returns sections for utils.image_understanding.process_sections, with text
paragraphs and pictures in shape order.
"""
from pptx import Presentation

from utils import jobs
from utils.image_understanding import ImageRef


def _picture_blob(shape) -> bytes | None:
    """The image bytes of a picture shape (incl. picture placeholders), else None."""
    try:
        return shape.image.blob
    except (AttributeError, ValueError, KeyError):
        return None


def parse_pptx(file_path: str) -> list[dict]:
    """Return a list of {slide_number, parts} dicts, one per slide, in order."""
    presentation = Presentation(file_path)
    sections = []
    # Pre-scan: picture shapes, counted without decoding (the bytes are already
    # in memory with the package), so the job knows its image count up front.
    jobs.images_expected(sum(
        1 for slide in presentation.slides for shape in slide.shapes
        if not shape.has_text_frame and _picture_blob(shape)
    ))
    jobs.pages_found(len(presentation.slides))

    for index, slide in enumerate(presentation.slides, start=1):
        parts: list = []
        picture_number = 0
        for shape in slide.shapes:
            if shape.has_text_frame:
                for paragraph in shape.text_frame.paragraphs:
                    paragraph_text = "".join(run.text for run in paragraph.runs)
                    if paragraph_text:
                        parts.append(paragraph_text)
                continue
            blob = _picture_blob(shape)
            if blob:
                picture_number += 1
                parts.append(ImageRef(blob, source=f"slide {index} picture {picture_number}"))

        sections.append({"slide_number": index, "parts": parts})
        jobs.page_done()

    return sections
