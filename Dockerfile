FROM python:3.12-slim

# Tesseract for OCR (the English language data is only a "recommends" of
# tesseract-ocr, so it's listed explicitly). LibreOffice is not installed:
# legacy .ppt/.doc uploads get a 422 saying LibreOffice isn't installed;
# .pptx/.docx/.pdf/images work.
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # One OpenMP thread per Tesseract process (several OCR jobs run at once).
    OMP_THREAD_LIMIT=1 \
    # Fewer glibc malloc arenas: with many threads, the default (8 per core)
    # fragments memory and keeps RSS high long after images are freed.
    MALLOC_ARENA_MAX=2 \
    # Memory-sensitive limits for a 512 MB instance (see README).
    OCR_CONCURRENCY=2 \
    VISION_CONCURRENCY=2 \
    MAX_RSS_MB=420

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8000

# Render sets PORT; 8000 locally. One worker: the per-user rate limit is in memory.
CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
