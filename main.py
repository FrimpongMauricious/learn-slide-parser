"""FastAPI microservice that parses lecture/study material into structured,
per-slide or per-page text content. Intended to be called internally by a
Spring Boot backend — no auth or persistence layer here, just parsing.
"""
import os
import tempfile

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from parsers.docx_parser import parse_docx
from parsers.image_parser import parse_image
from parsers.pdf_parser import parse_pdf
from parsers.pptx_parser import parse_pptx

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
    file_type = detect_file_type(file.filename, file.content_type)

    if file_type is None:
        supported = ", ".join(SUPPORTED_TYPES.keys())
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Supported types: {supported}",
        )

    _, ext = os.path.splitext(file.filename or "")
    parser = SUPPORTED_TYPES[file_type]["parser"]

    # Persist the upload to a temp file so libraries that need a real
    # filesystem path (python-pptx, fitz, python-docx, Pillow) can open it.
    tmp_path = None
    try:
        contents = await file.read()
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(contents)
            tmp_path = tmp.name

        slides = parser(tmp_path)
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Failed to parse file '{file.filename}': {exc}",
        )
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

    return JSONResponse(
        {
            "filename": file.filename,
            "file_type": file_type,
            "slide_count": len(slides),
            "slides": slides,
        }
    )
