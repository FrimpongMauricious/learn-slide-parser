"""Extracts logical "slide" sections from DOCX files using python-docx.

A new section starts at each manual page break or heading paragraph. If the
document contains neither, the extracted text is split into fixed-size
chunks instead so the caller always gets more than one "slide" for a
reasonably long document.
"""
from docx import Document
from docx.oxml.ns import qn

PARAGRAPHS_PER_CHUNK = 10  # fallback chunk size when no breaks/headings exist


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


def parse_docx(file_path: str) -> list[dict]:
    """Return a list of {slide_number, text} dicts."""
    document = Document(file_path)
    paragraphs = [p for p in document.paragraphs]

    sections: list[list[str]] = []
    current: list[str] = []
    found_break = False

    for paragraph in paragraphs:
        text = paragraph.text.strip()

        if _is_heading(paragraph) or _has_page_break(paragraph):
            found_break = True
            if current:
                sections.append(current)
            current = [text] if text else []
            continue

        if text:
            current.append(text)

    if current:
        sections.append(current)

    if not found_break:
        # No headings or page breaks found: fall back to fixed-size chunks.
        all_lines = [p.text.strip() for p in paragraphs if p.text.strip()]
        sections = [
            all_lines[i : i + PARAGRAPHS_PER_CHUNK]
            for i in range(0, len(all_lines), PARAGRAPHS_PER_CHUNK)
        ] or [[]]

    return [
        {"slide_number": index, "text": "\n".join(section)}
        for index, section in enumerate(sections, start=1)
    ]
