"""Extracts per-slide text from PPTX files using python-pptx."""
from pptx import Presentation


def parse_pptx(file_path: str) -> list[dict]:
    """Return a list of {slide_number, text} dicts, one per slide, in order."""
    presentation = Presentation(file_path)
    slides = []

    for index, slide in enumerate(presentation.slides, start=1):
        texts = []
        for shape in slide.shapes:
            if not shape.has_text_frame:
                continue
            for paragraph in shape.text_frame.paragraphs:
                paragraph_text = "".join(run.text for run in paragraph.runs)
                if paragraph_text:
                    texts.append(paragraph_text)

        slides.append({"slide_number": index, "text": "\n".join(texts)})

    return slides
