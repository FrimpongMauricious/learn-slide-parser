# Slide Parser Service

A standalone Python microservice that parses lecture/study material (PPTX, PDF, DOCX, images)
into structured, per-slide or per-page text content. Meant to be called internally by another
backend (e.g. a Spring Boot service) — it has no auth or database layer.

## Supported file types

| Type         | Extensions              | Library used                                     | "Slide" unit                                                   |
|--------------|-------------------------|--------------------------------------------------|----------------------------------------------------------------|
| PPTX         | `.pptx`                 | python-pptx                                      | one per slide                                                  |
| PDF          | `.pdf`                  | PyMuPDF (fitz)                                   | one per page                                                   |
| DOCX         | `.docx`                 | python-docx                                      | one per heading/page break (or fixed-size chunk if none found) |
| Image        | `.png`, `.jpg`, `.jpeg` | pytesseract (OCR)                                | whole image = 1 slide                                          |
| PPT (legacy) | `.ppt`                  | LibreOffice (converted to `.pptx`) + python-pptx | one per slide                                                  |
| DOC (legacy) | `.doc`                  | LibreOffice (converted to `.docx`) + python-docx | one per heading/page break (or fixed-size chunk if none found) |

Legacy `.ppt`/`.doc` uploads are first converted to `.pptx`/`.docx` via headless
LibreOffice (see `utils/legacy_converter.py`), then parsed with the same
parser used for native uploads of that format. The response's `file_type`
reflects the resolved modern type (`pptx`/`docx`), not `ppt`/`doc`.

## Prerequisites

- Python 3.10+
- **Tesseract OCR** installed as a system dependency (required for image parsing —
  the `pytesseract` Python package is only a wrapper and will not work without it).
- **LibreOffice** installed as a system dependency (required for legacy `.ppt`/`.doc`
  support — it's invoked via `subprocess` as an external program, not a Python package,
  so `pip install` alone will not make it available).
- A **Claude API key** (required for `POST /generate-questions`, and used by
  `POST /parse` to describe diagrams and charts; without one, `/parse` still works
  but skips figure descriptions).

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

### Installing LibreOffice (for legacy .ppt/.doc support)

**Windows**
1. Download the installer from [libreoffice.org](https://www.libreoffice.org/download/download/).
2. Run it (default install path: `C:\Program Files\LibreOffice\program\soffice.exe`).
3. Add that folder to your `PATH`, or reference `soffice.exe` directly — same situation
   as Tesseract above:
   ```python
   import utils.legacy_converter as legacy_converter
   legacy_converter.SOFFICE_CMD = r"C:\Program Files\LibreOffice\program\soffice.exe"
   ```

**macOS**
```bash
brew install --cask libreoffice
```

**Linux (Debian/Ubuntu)**
```bash
sudo apt-get update
sudo apt-get install libreoffice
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

# 3. Set up your .env file (see "Setting up the Claude API key" below)
cp .env.example .env

# 4. Run the service
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The service will be available at `http://localhost:8000`.

### Setting up the Claude API key

`POST /generate-questions` calls the Claude API and needs an API key. Locally, this
is loaded from a `.env` file via `python-dotenv` (see `utils/question_generator.py`):

1. Copy the example file: `cp .env.example .env` (Windows: `copy .env.example .env`).
2. Open `.env` and set `ANTHROPIC_API_KEY` to a real key from
   [platform.claude.com](https://platform.claude.com/settings/keys).
3. `.env` is already covered by `.gitignore` — it will never be committed. Only
   `.env.example` (with a placeholder value) is tracked in git.

If `ANTHROPIC_API_KEY` isn't set, `/generate-questions` returns a `500` with a clear
message instead of crashing; `/parse`, `/health`, etc. are unaffected.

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
    { "slide_number": 1, "text": "Introduction to Databases", "figures_described": 0, "ocr_used": false },
    { "slide_number": 2, "text": "...\n[Figure: ...]", "figures_described": 1, "ocr_used": false }
  ]
}
```

Images inside the file are read too (PDF page images, and whole pages with under 15
words rendered at 150 dpi; PPTX pictures; DOCX body images, in document order):

- Images under 150 px on a side, under 2 KB, or repeated 3+ times in the file (logos)
  are skipped.
- An image with 80+ OCR words contributes its OCR text (`ocr_used: true`). Rendered
  scan pages with fewer words also keep their OCR text unless over 60% of their ink
  is outside the text (a diagram or chart). Embedded images with 40+ words and under
  35% of their ink outside the text (e.g. a screenshot of a paragraph) use OCR too.
- Other images are described by Claude (`claude-haiku-5-5`) and appended as
  `[Figure: ...]` (`figures_described` counts them). At most 10 descriptions per file;
  images are downscaled to 1024 px on the longest side first.
- If an image isn't described (cap reached, call failed, no key, no educational
  content), its OCR text is kept, so OCR text is never lost.

- **400** — unsupported file type (message lists the supported types).
- **422** — the file could not be parsed (corrupted file, OCR failure, etc.).
- **503** `AI_UNAVAILABLE` — account-level Claude error while describing images
  (invalid key, billing, model not found).

### `POST /generate-questions`

Accepts JSON in the same shape as a `/parse` response (so the two endpoints chain
directly — parse a file, then feed the result straight in here) and generates
multiple-choice questions per slide using the Claude API (`claude-haiku-5-5`):

```json
{
  "filename": "lecture1.pptx",
  "file_type": "pptx",
  "slide_count": 12,
  "slides": [
    { "slide_number": 1, "text": "Introduction to Databases" },
    { "slide_number": 2, "text": "A database is an organized collection of data..." }
  ],
  "target_count": 20
}
```

`target_count` is optional (integer 1–50, default 20; anything else is a `422`). It is
the total number of questions to generate across the whole file.

`avoid_questions` is optional: up to 200 questions already in the deck, to regenerate
different ones. Each item is a string, or `{"question_text": "...", "slide_number": 3}`
(both forms can be mixed). Tagged questions are shown only in their slide's prompt;
untagged ones are shown in every prompt (the 30 most relevant per slide). Generated
questions whose text overlaps an avoid question by more than 80% are dropped.

Returns:

```json
{
  "filename": "lecture1.pptx",
  "total_questions_generated": 2,
  "questions": [
    {
      "slide_number": 2,
      "question_text": "What is a database?",
      "options": [
        "An organized collection of data",
        "A programming language",
        "A type of network cable",
        "A web browser"
      ],
      "correct_answer": "An organized collection of data",
      "difficulty": "easy",
      "topic_tag": "Databases"
    }
  ],
  "requested_count": 20,
  "content_limited": true
}
```

Notes:

- Slides with very little text (title slides, "THANK YOU" slides, etc. — fewer than
  ~15 words) are skipped rather than forced into a low-quality question.
- `target_count` is split across the remaining slides in proportion to their length.
  Each slide can hold at most one question per 50 words (minimum 1, maximum 8). If
  the first pass comes up short, one top-up round asks the slides with room left for
  new questions (near-duplicates are dropped). The result never exceeds `target_count`.
- `content_limited` is `true` when fewer than `requested_count` questions came back,
  usually because the file doesn't have enough content.
- If a slide's AI response isn't valid JSON, doesn't have exactly 4 options, or the
  `correct_answer` doesn't match one of them, that slide's questions are dropped and
  a warning is logged — it does not fail the whole request.
- **500** — `ANTHROPIC_API_KEY` isn't configured (see "Setting up the Claude API key" above).
- **503** `{"detail": "AI question generation is temporarily unavailable.", "code": "AI_UNAVAILABLE"}`
  — account-level failure (invalid key, billing problem, spend limit reached). Not
  retried; the real reason is logged server-side.
- Claude rate limits/overload/timeouts/API errors on an individual slide are retried
  up to 2 times, then logged and skipped; remaining slides are still processed.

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

# Legacy PPT (converted to PPTX before parsing)
curl -X POST http://localhost:8000/parse \
  -F "file=@old_lecture.ppt"

# Legacy DOC (converted to DOCX before parsing)
curl -X POST http://localhost:8000/parse \
  -F "file=@old_handout.doc"

# Generate questions: pipe a /parse response straight into /generate-questions
curl -X POST http://localhost:8000/parse -F "file=@lecture.pptx" \
  | curl -X POST http://localhost:8000/generate-questions \
      -H "Content-Type: application/json" \
      -d @-
```

Or from a saved file:

```bash
curl -X POST http://localhost:8000/parse -F "file=@lecture.pptx" -o parsed.json
curl -X POST http://localhost:8000/generate-questions \
  -H "Content-Type: application/json" \
  -d @parsed.json
```

### Swagger UI

With the service running, open `http://localhost:8000/docs` for interactive
API docs. Expand `POST /generate-questions`, click "Try it out", paste in the
JSON body from a `/parse` response (or the example above), and click
"Execute" to see the generated questions.
