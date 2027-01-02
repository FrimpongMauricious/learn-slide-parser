# Slide Parser Service

A standalone Python microservice that parses lecture/study material (PPTX, PDF, DOCX, images)
into structured, per-slide or per-page text content, and generates quiz questions from it.
`/parse` and `/generate-questions` require the access token (JWT) issued by the Spring Boot
backend, so only logged-in app users can call them (see "Authentication" below). There is no
database layer.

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
3. Either add that folder to your `PATH`, or put the full path in `.env`:
   ```
   TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
   ```
   The service uses `TESSERACT_CMD` when it's set and `tesseract` from `PATH` otherwise
   (which is what the Docker image uses).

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
3. Add that folder to your `PATH`, or reference `soffice.exe` directly:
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

## Authentication

`POST /parse` and `POST /generate-questions` require the backend's access token:

```
Authorization: Bearer <access token>
```

- Set `JWT_SECRET` in `.env` to the **same value as the backend's** `JWT_SECRET`
  (at least 32 bytes; `.env.example` has a placeholder).
- The token must be HS256-signed with that secret, unexpired (`exp`), and carry the
  user's UUID in `sub` — exactly what the backend's `JwtService` issues (15-minute
  access tokens). Refresh tokens are not accepted here.
- A missing, malformed, expired or wrongly signed token gets
  **401** `{"detail": "Not authenticated"}` (with `WWW-Authenticate: Bearer`).
- If `JWT_SECRET` is missing or shorter than 32 bytes, both endpoints refuse every
  request with **500** `{"detail": "Authentication is not configured on the server."}`.
- `GET /health` stays public.

### Generation tickets

The parse and generate endpoints (sync and `/jobs`) also need a **one-time generation
ticket** from the backend, which enforces the daily limit (free users get 3 per day,
Premium unlimited). Calling the parser directly can't get around it.

```
Authorization: Bearer <access token>
X-Generation-Ticket: <ticket>
```

- A ticket is a JWT signed with the same `JWT_SECRET` (HS256) with `aud="learn-parser"`,
  `sub` = the user id, `jti` = the ticket id, `kind` (`UPLOAD` or `REGENERATE`) and `exp`.
  Its `sub` must be the access token's `sub`.
- Parse needs `kind: UPLOAD`; generate accepts `UPLOAD` or `REGENERATE`.
- Each ticket starts **at most one parse and one generate**. If that run fails (or is
  cancelled, or times out), the same ticket may start that step **once more**, so the
  app's Retry works without a new ticket. It never starts a second run while one is
  still going, and never after one succeeded. Requests refused before any work starts
  (400 unsupported type, 413 too large, 429 hourly limit or too many jobs) don't use it.
- Uses are kept in memory until the ticket expires (a restart forgets them, as it
  forgets jobs).
- Access tokens and tickets can't stand in for each other: an access token has no
  `aud`, so it is never a ticket, and any token with an `aud` is refused as an access
  token (**401**).

| Problem                                                   | Response                                   |
|-----------------------------------------------------------|--------------------------------------------|
| No `X-Generation-Ticket`                                  | **403** `{"detail": ..., "code": "TICKET_REQUIRED"}` |
| Bad signature, expired, wrong `aud`, another user's, wrong `kind` | **403** `{"detail": ..., "code": "TICKET_INVALID"}` |
| Already used for this step                                | **409** `{"detail": ..., "code": "TICKET_USED"}` |

The access token is checked first (401), then the ticket (403/409), then the hourly
limit (429).

`ENFORCE_TICKETS` (default `true`): set it to `false` only for a short transition.
Requests without a ticket are then allowed, with a WARNING logged for each; a ticket
that is sent is still checked and used up.

**Rate limit** (a second safety net behind the tickets): each user (token `sub`) may
make at most **20** `/generate-questions` requests per hour (sliding window). The 21st gets **429** with a message such as
`"Too many question generation requests: the limit is 20 per hour. Try again in about 12 minutes."`
and a `Retry-After` header (seconds). Every authenticated, valid request counts, even
ones that end in a 503. `/parse` is not limited. Counts are kept in memory: they reset
when the service restarts and aren't shared between multiple worker processes.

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
  each image is sent as a JPEG (quality 80) of at most 1280 px on the longest side.
- **Memory:** images are read as a stream, never all at once. They are read in
  document order, a small batch at a time (`max(OCR_CONCURRENCY, VISION_CONCURRENCY)`,
  default 2). Each image is decoded already shrunk to at most 1600 px on the longest
  side (large JPEGs decode directly at 1/2–1/8 scale; PDF pages render at a DPI that
  keeps them within 1600 px). It is OCR'd, described if needed, and freed once its
  text is kept. At most **40** images per file are read; the rest are skipped and
  logged.
- If an image isn't described (cap reached, call failed, no key, no educational
  content), its OCR text is kept, so OCR text is never lost.

- **400** — unsupported file type (message lists the supported types).
- **422** — the file could not be parsed (corrupted file, OCR failure, etc.).
- **413** `{"detail": "...", "code": "FILE_TOO_LARGE"}` — the upload is over 20 MB
  (`MAX_UPLOAD_MB`). Also returned by `POST /parse/jobs`, with no job created.
- **422** `{"detail": "This file is too heavy to read right now. Try again, or try a smaller part of it.",
  "code": "FILE_TOO_COMPLEX"}` — memory (this process plus its Tesseract
  subprocesses) went over `MAX_RSS_MB` (default 420) while reading the file. The
  request stops cleanly instead of the instance being killed.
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
- Every returned question's `correct_answer` is exactly one of its `options`. Options
  and answers are trimmed (inner spaces collapsed); an answer that matches an option
  only case-insensitively, or is given as a letter ("B", "(c)", "Option C") or a letter
  plus the option text ("B. Paris"), is replaced by that option's exact text. A
  question is dropped (with a warning) if its answer still matches no option, the
  letter and text disagree, or it has duplicate options or fewer than 2 / more than 6
  options; the top-up round can replace it.
- Answer biases are removed so a student can't beat chance by picking the longest
  option or a fixed letter:
  - **Positions:** the model's option order isn't trusted. Correct answers are spread
    evenly over the letters across the response (each letter within ±1, at most 3 in a
    row, no ABCD-style patterns); distractors are shuffled into the other slots.
    Exceptions: questions with options like "All of the above" / "Both A and B" keep
    their order, and all-numeric options (numbers, years, quantities, ranges with the
    same unit) are sorted ascending.
  - **Length and wording:** a question is flagged when its correct answer is longer
    than every distractor (or shorter than every distractor) by more than 30% *and*
    more than 12 characters, or is the only option repeating a distinctive word from
    the question. Flagged first-pass questions get their options rewritten in **one**
    batched Claude call per request. Questions still flagged afterwards are kept while
    under 20% of the deck, otherwise dropped (the top-up round can replace them). If the
    repair call fails, the questions are kept as they were.
  - One INFO line per request reports the correct-position counts, the correct-longest
    rate as generated vs returned, flagged/repaired/dropped counts and exceptions.
- If a slide's AI response isn't valid JSON or doesn't have the expected fields and
  types, that slide's questions are dropped and a warning is logged — it does not fail
  the whole request.
- **401** — missing or invalid access token; **403**/**409** — missing, invalid or used
  generation ticket; **429** — more than 20 requests in the last hour for this user
  (see "Authentication" above).
- **500** — `ANTHROPIC_API_KEY` isn't configured (see "Setting up the Claude API key" above).
- **503** `{"detail": "AI question generation is temporarily unavailable.", "code": "AI_UNAVAILABLE"}`
  — account-level failure (invalid key, billing problem, spend limit reached). Not
  retried; the real reason is logged server-side.
- Claude rate limits/overload/timeouts/API errors on an individual slide are retried
  up to 2 times, then logged and skipped; remaining slides are still processed.

## Background jobs (live progress)

The same work as `/parse` and `/generate-questions`, run in the background so the app
can show progress. The sync endpoints are unchanged. Same input and the same auth,
generation ticket included (a ticket's parse or generate can run as a job or sync, not both).

- `POST /parse/jobs` (multipart `file`), `POST /generate-questions/jobs` (JSON) →
  **202** `{"job_id": "..."}` right away. A ticket problem (403/409), an unsupported
  file type (400), an invalid body (422) or the hourly limit (429) is reported
  immediately, with no job created.
  Generate jobs count toward the same 20-per-hour limit.
- `GET /jobs/{job_id}` →
  ```json
  {"job_id": "...", "status": "running", "stage": "writing",
   "progress": {"current": 3, "total": 6},
   "detail": {"sections_done": 3, "sections_total": 3, "questions_kept": 6, "target": 12},
   "questions_so_far": 6,
   "started_at": "2026-12-28T02:24:33.573Z", "updated_at": "2026-12-28T02:24:33.637Z"}
  ```
  `status` is `running`, `done`, `failed` or `cancelled`. `result` (the sync endpoint's
  body) appears only when `done`; `error` (`{"code", "message"}`) only when `failed`.
  Codes: `AI_UNAVAILABLE`, `AI_NOT_CONFIGURED`, `PARSE_FAILED`, `FILE_TOO_COMPLEX`,
  `JOB_TIMEOUT`, `INTERNAL_ERROR`.
- `DELETE /jobs/{job_id}` cancels: no new AI/OCR call starts for that job (calls
  already running may finish) and its status becomes `cancelled` at once.
- Only the job's creator (token `sub`) can see or cancel it; anyone else gets **404**.
  At most **2** running jobs per user; a third gets **429** with `"code": "TOO_MANY_JOBS"`.

**Stages:** parse: `reading` → `reading_images` (only if there are images) →
`finishing`. Generate: `writing` → `checking_quality` → `topping_up` (only if needed)
→ `finishing`.

**Progress** is one counter per job, updated as work completes: `current` never
decreases, and `total` is set once and may grow once when a later stage adds work.
- Parse: pages/slides (DOCX: paragraphs) read, then +2 per kept image (its OCR, then
  its resolution: OCR text kept or vision description done).
- Generate: sections answered, then + the top-up calls.

`detail` gives the named counts behind `progress`, for display text:
- Parse: `{"unit", "pages_done", "pages_total", "images_done", "images_total"}`.
  `unit` says what a "page" is: `"page"` (PDF), `"slide"` (PPTX/PPT), `"paragraph"`
  (DOCX/DOC) or `"image"` (PNG/JPG upload). `images_total` is set by a quick pre-scan before the
  first page is reported, so the app knows the image count from the start:
  - PDF: one per page with under 15 words of text (rendered whole), otherwise its
    distinct embedded images.
  - PPTX: picture shapes. DOCX: inline images. Image upload: 1.
  - 0 for a text-only file.

  No image is decoded for the pre-scan. Afterwards `images_total` can only go
  **down**, to the number actually read, when decorative, tiny or repeated images are
  skipped or the 40-image limit applies. It never goes up. `images_done` counts
  images fully handled (OCR, plus the description if one was made) and never exceeds
  `images_total`.
- Generate: `{"sections_done", "sections_total", "questions_kept", "target"}`. Top-up
  calls aren't counted as sections; they only add to `progress`. `questions_kept`
  can drop at `checking_quality`.

**Time limit:** a job still running after **10 minutes** fails with
`{"code": "JOB_TIMEOUT", "message": "This took too long. Please try again."}`. Its
slot is freed at once, and any work still running is discarded, as with cancel.

`questions_so_far` (generate only) is the valid questions kept so far. It can go
**down** at `checking_quality` when give-aways are dropped. `progress` is `null` until
a total is known.

**Storage:** in memory, one process. Finished jobs are deleted 15 minutes after they
end, and a restart loses all jobs. In both cases `GET` returns 404: treat that as
"lost, retry". Jobs and sync requests share the same process-wide limits: 5 Claude
calls and 4 OCR runs at once.

## curl examples

`/parse` and `/generate-questions` need an access token: log in through the backend and
put the `accessToken` it returns in `TOKEN`:

```bash
TOKEN="<access token from the backend login>"

# Health check (no token needed)
curl http://localhost:8000/health

# PPTX
curl -X POST http://localhost:8000/parse -H "Authorization: Bearer $TOKEN" \
  -F "file=@lecture.pptx"

# PDF
curl -X POST http://localhost:8000/parse -H "Authorization: Bearer $TOKEN" \
  -F "file=@notes.pdf"

# DOCX
curl -X POST http://localhost:8000/parse -H "Authorization: Bearer $TOKEN" \
  -F "file=@handout.docx"

# Image (OCR)
curl -X POST http://localhost:8000/parse -H "Authorization: Bearer $TOKEN" \
  -F "file=@whiteboard.png"

# Legacy PPT (converted to PPTX before parsing)
curl -X POST http://localhost:8000/parse -H "Authorization: Bearer $TOKEN" \
  -F "file=@old_lecture.ppt"

# Legacy DOC (converted to DOCX before parsing)
curl -X POST http://localhost:8000/parse -H "Authorization: Bearer $TOKEN" \
  -F "file=@old_handout.doc"

# Generate questions: pipe a /parse response straight into /generate-questions
curl -X POST http://localhost:8000/parse -H "Authorization: Bearer $TOKEN" -F "file=@lecture.pptx" \
  | curl -X POST http://localhost:8000/generate-questions \
      -H "Authorization: Bearer $TOKEN" \
      -H "Content-Type: application/json" \
      -d @-
```

Or from a saved file:

```bash
curl -X POST http://localhost:8000/parse -H "Authorization: Bearer $TOKEN" -F "file=@lecture.pptx" -o parsed.json
curl -X POST http://localhost:8000/generate-questions \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d @parsed.json
```

### Swagger UI

With the service running, open `http://localhost:8000/docs` for interactive
API docs. Click "Authorize" and paste an access token (without the `Bearer ` prefix)
first. Expand `POST /generate-questions`, click "Try it out", paste in the
JSON body from a `/parse` response (or the example above), and click
"Execute" to see the generated questions.

## Deploying to Render

The repo includes a `Dockerfile` (Python 3.12 slim + Tesseract, runs as a non-root user)
and a `.dockerignore` that keeps `.env`, `.git`, `tests/` and caches out of the image.

1. In Render, create a **Web Service** from this repository and choose the **Docker**
   runtime. Render builds the `Dockerfile` itself; no build or start command is needed.
2. Under **Environment**, add:

   | Variable            | Value                                                                 |
   |---------------------|-----------------------------------------------------------------------|
   | `ANTHROPIC_API_KEY` | Your Claude API key.                                                  |
   | `JWT_SECRET`        | Exactly the same value as the backend's `JWT_SECRET` (32+ bytes).     |
   | `ENFORCE_TICKETS`   | Leave unset (`true`). `false` only during the ticket rollout.         |

   Don't set `PORT` (Render provides it; the container listens on `${PORT:-8000}`) or
   `TESSERACT_CMD` (Tesseract is on `PATH` in the image). `OMP_THREAD_LIMIT=1` is set in
   the image.
3. Set the **Health Check Path** to `/health`.
4. Point the backend and the mobile app (`EXPO_PUBLIC_PARSER_URL`) at the service's
   `https://<name>.onrender.com` URL.

Notes:
- The container runs **one** uvicorn worker on purpose: the per-user rate limit and the
  used generation tickets are kept in memory, so more workers or instances would each keep their own count. Don't scale
  to multiple instances without moving the limit to shared storage (e.g. Redis).
- LibreOffice isn't in the image, so legacy `.ppt`/`.doc` uploads return a `422`
  explaining that LibreOffice isn't installed. `.pptx`, `.docx`, `.pdf` and images work.
- `.env` is never copied into the image; all secrets come from Render's environment.
- **Memory (512 MB free instance):** the image sets these. Override them in Render's
  environment if you move to a bigger instance:

  | Variable             | Default | Meaning                                                        |
  |----------------------|---------|----------------------------------------------------------------|
  | `OCR_CONCURRENCY`    | 2       | Tesseract runs at once, process-wide                           |
  | `VISION_CONCURRENCY` | 2       | Images held for vision calls at once, per file                 |
  | `MAX_RSS_MB`         | 420     | Above this, a file fails with `FILE_TOO_COMPLEX`               |
  | `MAX_UPLOAD_MB`      | 20      | Larger uploads get `413 FILE_TOO_LARGE`                        |
  | `MALLOC_ARENA_MAX`   | 2       | Fewer glibc arenas: less fragmentation with many threads       |

  The parse summary line logs `peak memory N MB`, and each job's end line logs its
  peak. Set the log level to DEBUG to see memory at each job stage and after each
  image batch. `python tests/memory_probe.py` measures a 24-photo PDF locally.

To try the image locally (with Docker installed):

```bash
docker build -t slide-parser .
docker run --rm -p 8000:8000 --env-file .env -e TESSERACT_CMD= slide-parser
```

(`-e TESSERACT_CMD=` clears the Windows path from your local `.env` so the image's
Linux `tesseract` is used.)
