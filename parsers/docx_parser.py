"""Extracts logical "slide" sections from DOCX files using python-docx.

A new section starts at each manual page break or heading paragraph. If the
document contains neither, the extracted text is split into fixed-size
chunks instead so the caller always gets more than one "slide" for a
reasonably long document.

Images referenced from the document body (word/media/*) are kept in document
order within the section they belong to, as ImageRef parts for
utils.image_understanding.process_sections.
"""
from docx import Document
from docx.oxml.ns import qn

from utils import jobs
from utils.image_understanding import ImageRef

PARAGRAPHS_PER_CHUNK = 10  # fallback chunk size when no breaks/headings exist

_R_EMBED = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"
_R_ID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"


def _has_page_break(paragraph) -> bool:
    if paragraph.paragraph_format.page_break_before:
        return True
    for run in paragraph.runs:
        for br in run._element.findall(qn("w:br")):
            if br.get(qn("w:type")) == "page":
                return True
    return False


def _is_heading(paragraph) -> bool:
    style_name = paragraph.style.name if paragraph.style else ""
    return style_name.lower().startswith("heading")


def _paragraph_images(paragraph, document) -> list[bytes]:
    """Image bytes referenced by this paragraph (DrawingML blips and legacy VML), in order."""
    related = document.part.related_parts
    blobs = []
    for element in paragraph._element.iter():
        tag = element.tag
        if tag == qn("a:blip"):
            rel_id = element.get(_R_EMBED)
        elif tag.endswith("}imagedata"):  # v:imagedata in legacy VML pictures
            rel_id = element.get(_R_ID)
        else:
            continue
        part = related.get(rel_id) if rel_id else None
        blob = getattr(part, "blob", None)
        if blob:
            blobs.append(blob)
    return blobs


def parse_docx(file_path: str) -> list[dict]:
    """Return a list of {slide_number, parts} dicts."""
    document = Document(file_path)
    paragraphs = [p for p in document.paragraphs]

    # Pre-scan: inline images (DrawingML and VML) per paragraph, counted
    # without decoding, so the job knows its image count up front.
    jobs.images_expected(sum(len(_paragraph_images(p, document)) for p in paragraphs))

    # Per paragraph, in order: its stripped text and the images it references.
    # Job progress counts paragraphs read.
    jobs.pages_found(len(paragraphs))
    items = []
    for p in paragraphs:
        items.append((p.text.strip(), _paragraph_images(p, document), p))
        jobs.page_done()
    image_counter = 0

    def image_refs(blobs):
        nonlocal image_counter
        refs = []
        for blob in blobs:
            image_counter += 1
            refs.append(ImageRef(blob, source=f"document image {image_counter}"))
        return refs

    sections: list[list] = []
    current: list = []
    found_break = False

    for text, blobs, paragraph in items:
        if _is_heading(paragraph) or _has_page_break(paragraph):
            found_break = True
            if current:
                sections.append(current)
            current = [text] if text else []
            current.extend(image_refs(blobs))
            continue

        if text:
            current.append(text)
        current.extend(image_refs(blobs))

    if current:
        sections.append(current)

    if not found_break:
        # No headings or page breaks found: fall back to fixed-size chunks of
        # PARAGRAPHS_PER_CHUNK text lines; images stay in the chunk where they appear.
        image_counter = 0
        sections = []
        chunk: list = []
        lines_in_chunk = 0
        for text, blobs, _paragraph in items:
            if text:
                if lines_in_chunk == PARAGRAPHS_PER_CHUNK:
                    sections.append(chunk)
                    chunk, lines_in_chunk = [], 0
                chunk.append(text)
                lines_in_chunk += 1
            chunk.extend(image_refs(blobs))
        if chunk:
            sections.append(chunk)
        sections = sections or [[]]

    return [
        {"slide_number": index, "parts": section}
        for index, section in enumerate(sections, start=1)
    ]
