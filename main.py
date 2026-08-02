"""FastAPI microservice that parses lecture/study material into structured,
per-slide or per-page text content. Intended to be called internally by a
Spring Boot backend — no auth or persistence layer here, just parsing.
"""
import os
import shutil
import tempfile

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from parsers.docx_parser import parse_docx
from parsers.image_parser import parse_image
from parsers.pdf_parser import parse_pdf
from parsers.pptx_parser import parse_pptx
from utils.legacy_converter import convert_legacy_office

app = FastAPI(title="Slide Parser Service")

# Maps a detected file_type to (parser function, extensions, mime types).
SUPPORTED_TYPES = {
    "pptx": {
        "parser": parse_pptx,
        "extensions": (".pptx",),
        "mimetypes": (
            "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        ),
    },
    "pdf": {
        "parser": parse_pdf,
        "extensions": (".pdf",),
        "mimetypes": ("application/pdf",),
    },
    "docx": {
        "parser": parse_docx,
        "extensions": (".docx",),
        "mimetypes": (
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ),
    },
    "image": {
        "parser": parse_image,
        "extensions": (".png", ".jpg", ".jpeg"),
        "mimetypes": ("image/png", "image/jpeg"),
    },
}

# Legacy Office formats we accept by converting them to a modern format first
# (via LibreOffice, see utils/legacy_converter.py) and then reusing the
# existing parser for the resolved type below.
LEGACY_EXTENSIONS = {
    ".ppt": "pptx",
    ".doc": "docx",
}


def detect_file_type(filename: str, content_type: str | None) -> str | None:
    """Detect the file type from its extension, falling back to MIME type."""
    _, ext = os.path.splitext(filename or "")
    ext = ext.lower()

    for file_type, info in SUPPORTED_TYPES.items():
        if ext in info["extensions"]:
            return file_type

    if content_type:
        for file_type, info in SUPPORTED_TYPES.items():
            if content_type in info["mimetypes"]:
                return file_type

    return None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/parse")
async def parse(file: UploadFile = File(...)):
    _, ext = os.path.splitext(file.filename or "")
    ext = ext.lower()

    # Legacy .ppt/.doc uploads resolve straight to the modern type they'll be
    # converted to (e.g. "pptx"), so the rest of the pipeline treats them
    # identically to a native .pptx/.docx upload.
    is_legacy = ext in LEGACY_EXTENSIONS
    if is_legacy:
        file_type = LEGACY_EXTENSIONS[ext]
    else:
        file_type = detect_file_type(file.filename, file.content_type)

    if file_type is None:
        supported = ", ".join(list(SUPPORTED_TYPES.keys()) + [e.lstrip(".") for e in LEGACY_EXTENSIONS])
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Supported types: {supported}",
        )

    parser = SUPPORTED_TYPES[file_type]["parser"]

    # Persist the upload (and, for legacy formats, its converted copy) inside
    # a dedicated temp directory so libraries that need a real filesystem
    # path (python-pptx, fitz, python-docx, Pillow, LibreOffice) can open it.
    tmp_dir = tempfile.mkdtemp(prefix="slide_parser_")
    try:
        contents = await file.read()
        upload_path = os.path.join(tmp_dir, f"upload{ext}")
        with open(upload_path, "wb") as tmp_file:
            tmp_file.write(contents)

        if is_legacy:
            parse_path = convert_legacy_office(upload_path, file_type)
        else:
            parse_path = upload_path

        slides = parser(parse_path)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Failed to parse file '{file.filename}': {exc}",
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return JSONResponse(
        {
            "filename": file.filename,
            "file_type": file_type,
            "slide_count": len(slides),
            "slides": slides,
        }
    )
