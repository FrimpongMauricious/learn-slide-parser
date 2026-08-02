# Slide Parser Service

A standalone Python microservice that parses lecture/study material (PPTX, PDF, DOCX, images)
into structured, per-slide or per-page text content. Meant to be called internally by another
backend (e.g. a Spring Boot service) — it has no auth or database layer.

## Supported file types

| Type   | Extensions           | Library used       | "Slide" unit          |
|--------|-----------------------|---------------------|------------------------|
| PPTX   | `.pptx`               | python-pptx         | one per slide          |
| PDF    | `.pdf`                | PyMuPDF (fitz)       | one per page           |
| DOCX   | `.docx`               | python-docx          | one per heading/page break (or fixed-size chunk if none found) |
| Image  | `.png`, `.jpg`, `.jpeg` | pytesseract (OCR)   | whole image = 1 slide  |

## Prerequisites

- Python 3.10+
- **Tesseract OCR** installed as a system dependency (required for image parsing —
  the `pytesseract` Python package is only a wrapper and will not work without it).

### Installing Tesseract OCR

**Windows**
1. Download the installer from the [UB Mannheim Tesseract build](https://github.com/UB-Mannheim/tesseract/wiki).
2. Run it and note the install path (default: `C:\Program Files\Tesseract-OCR\tesseract.exe`).
3. Add that folder to your `PATH`, or set it explicitly in Python before parsing:
   ```python
   import pytesseract
   pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
   ```

**macOS**
```bash
brew install tesseract
```

**Linux (Debian/Ubuntu)**
```bash
sudo apt-get update
sudo apt-get install tesseract-ocr
```

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Run the service
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The service will be available at `http://localhost:8000`.

## Endpoints

### `GET /health`

Returns `{"status": "ok"}` — use this for liveness checks.

### `POST /parse`

Accepts a single file upload (`multipart/form-data`, field name `file`) and returns:

```json
{
  "filename": "lecture1.pptx",
  "file_type": "pptx",
  "slide_count": 12,
  "slides": [
    { "slide_number": 1, "text": "Introduction to Databases" },
    { "slide_number": 2, "text": "..." }
  ]
}
```

- **400** — unsupported file type (message lists the supported types).
- **422** — the file could not be parsed (corrupted file, OCR failure, etc.).

## curl examples

```bash
# Health check
curl http://localhost:8000/health

# PPTX
curl -X POST http://localhost:8000/parse \
  -F "file=@lecture.pptx"

# PDF
curl -X POST http://localhost:8000/parse \
  -F "file=@notes.pdf"

# DOCX
curl -X POST http://localhost:8000/parse \
  -F "file=@handout.docx"

# Image (OCR)
curl -X POST http://localhost:8000/parse \
  -F "file=@whiteboard.png"
```
