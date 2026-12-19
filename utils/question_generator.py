"""Generates multiple-choice questions from slide text using the OpenAI API.

Each slide's text is sent to the model independently: one bad or rate-limited
slide should never take down the rest of the batch, so every OpenAI/JSON/
schema failure here is caught, logged, and turned into "no questions for this
slide" rather than an exception that propagates up.

The one exception is account-level failures (exhausted quota/credits, invalid
API key): those affect every slide identically, so they raise
AIServiceUnavailableError immediately instead of being retried per slide.
"""
import json
import logging
import os
import time

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    InternalServerError,
    OpenAI,
    OpenAIError,
    RateLimitError,
)

load_dotenv()

logger = logging.getLogger(__name__)

MODEL = "gpt-4o-mini"

# Slides with fewer words than this (title slides, "THANK YOU" slides, etc.)
# are skipped rather than forced into a question.
MIN_WORDS_FOR_QUESTIONS = 15

VALID_DIFFICULTIES = {"easy", "medium", "hard"}

# OpenAI returns these codes with HTTP 429 when the account itself can't serve
# requests (as opposed to a transient per-minute rate limit). Retrying them is
# pointless, so they abort the whole batch.
ACCOUNT_LEVEL_ERROR_CODES = {"insufficient_quota", "credit_balance_exhausted"}

# The SDK's own retries are disabled (max_retries=0 on the client) so that
# account-level 429s fail instantly; transient errors are retried here instead,
# matching the SDK's default of 2 retries.
MAX_TRANSIENT_RETRIES = 2
MAX_RETRY_DELAY_SECONDS = 8.0


class AIServiceUnavailableError(Exception):
    """The OpenAI account can't serve any request (quota exhausted, bad key).

    Raised instead of returning [] so callers can stop the whole batch and
    report the outage, rather than mistaking it for "no content".
    """

SYSTEM_PROMPT = """You are an assistant that writes multiple-choice quiz questions from lecture slide content.

Given the text of a single slide, generate 1 to 3 multiple-choice questions based ONLY on the provided content — do not invent facts that aren't in the text.

Rules for each question:
- Exactly 4 answer options.
- Exactly one option is correct, and "correct_answer" must exactly match one of the 4 option strings.
- Assign a "difficulty" of "easy", "medium", or "hard".
- Assign a short "topic_tag" summarizing the slide's subject.

Return ONLY valid JSON, no prose, no markdown code fences, matching exactly this schema:
{
  "questions": [
    {
      "question_text": "string",
      "options": ["string", "string", "string", "string"],
      "correct_answer": "string (must exactly match one of the options)",
      "difficulty": "easy" | "medium" | "hard",
      "topic_tag": "string"
    }
  ]
}
"""


def get_openai_client() -> OpenAI:
    """Build the OpenAI client from the configured API key.

    Raises:
        RuntimeError: if OPENAI_API_KEY isn't set. This is a config problem
            (not a per-slide transient failure), so callers should treat it
            as fatal for the whole request rather than skipping and retrying.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Copy .env.example to .env and fill in "
            "your key, or export it as an environment variable."
        )
    # max_retries=0: the SDK would otherwise retry every 429 (including
    # insufficient_quota) with backoff, burning seconds per slide on a dead
    # account. Transient errors are retried in generate_questions_for_slide.
    return OpenAI(api_key=api_key, max_retries=0)


def should_skip_slide(text: str) -> bool:
    """True for slides too short to meaningfully quiz on."""
    return len(text.split()) < MIN_WORDS_FOR_QUESTIONS


def _is_account_level_error(exc: OpenAIError) -> bool:
    """True for errors that mean the account itself is unusable."""
    if isinstance(exc, AuthenticationError):
        return True
    if isinstance(exc, RateLimitError):
        return exc.code in ACCOUNT_LEVEL_ERROR_CODES or exc.type in ACCOUNT_LEVEL_ERROR_CODES
    return False


def _retry_delay(exc: OpenAIError, attempt: int) -> float:
    """Seconds to wait before retry number `attempt` (0-based).

    Honors a server-sent Retry-After header when present, otherwise uses
    exponential backoff (0.5s, 1s, ...), capped at MAX_RETRY_DELAY_SECONDS.
    """
    response = getattr(exc, "response", None)
    if response is not None:
        retry_after = response.headers.get("retry-after")
        try:
            if retry_after is not None:
                return min(max(float(retry_after), 0.0), MAX_RETRY_DELAY_SECONDS)
        except ValueError:
            pass
    return min(0.5 * (2 ** attempt), MAX_RETRY_DELAY_SECONDS)


def _validate_response(parsed: object) -> list[dict] | None:
    """Validate the full parsed AI response against the required schema.

    Returns the list of question dicts if every question in the response is
    well-formed, or None if any part of the response is malformed — in which
    case the caller drops the whole slide's questions rather than picking out
    the valid ones, since a partially-malformed response suggests the model
    didn't follow the schema and shouldn't be trusted piecemeal.
    """
    if not isinstance(parsed, dict):
        return None

    questions = parsed.get("questions")
    if not isinstance(questions, list) or not questions:
        return None

    for question in questions:
        if not isinstance(question, dict):
            return None

        options = question.get("options")
        if not isinstance(options, list) or len(options) != 4:
            return None
        if not all(isinstance(option, str) and option for option in options):
            return None

        if question.get("correct_answer") not in options:
            return None

        if question.get("difficulty") not in VALID_DIFFICULTIES:
            return None

        question_text = question.get("question_text")
        if not isinstance(question_text, str) or not question_text.strip():
            return None

        topic_tag = question.get("topic_tag")
        if not isinstance(topic_tag, str) or not topic_tag.strip():
            return None

    return questions


def generate_questions_for_slide(client: OpenAI, slide_number: int, text: str) -> list[dict]:
    """Generate and validate MCQs for a single slide's text.

    Returns a list of validated question dicts, each tagged with
    "slide_number". Returns an empty list (never raises) if the slide is
    skipped for having too little content, the OpenAI call fails, or the AI
    response fails schema validation — all of those are logged and treated as
    "no questions for this slide".

    Raises:
        AIServiceUnavailableError: on account-level failures (exhausted
            quota/credits, 401 authentication errors). These are not retried
            and the caller should stop processing further slides.
    """
    if should_skip_slide(text):
        logger.info("Slide %d: skipped (too little content to quiz on).", slide_number)
        return []

    attempt = 0
    while True:
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": text},
                ],
                temperature=0.7,
                response_format={"type": "json_object"},
            )
            break
        except OpenAIError as exc:
            if _is_account_level_error(exc):
                # Same failure for every slide: don't retry, don't continue.
                raise AIServiceUnavailableError(
                    f"OpenAI account-level error on slide {slide_number}: {exc}"
                ) from exc

            transient = isinstance(exc, (RateLimitError, APIConnectionError, InternalServerError))
            if transient and attempt < MAX_TRANSIENT_RETRIES:
                delay = _retry_delay(exc, attempt)
                attempt += 1
                logger.info(
                    "Slide %d: transient OpenAI error, retry %d/%d in %.1fs. %s",
                    slide_number, attempt, MAX_TRANSIENT_RETRIES, delay, exc,
                )
                time.sleep(delay)
                continue

            if isinstance(exc, RateLimitError):
                logger.warning("Slide %d: OpenAI rate limit hit, skipping this slide. %s", slide_number, exc)
            elif isinstance(exc, APITimeoutError):
                logger.warning("Slide %d: OpenAI request timed out, skipping this slide. %s", slide_number, exc)
            else:
                # Catch-all for any other OpenAI SDK error (server errors, etc.)
                # so a single slide's failure can't take down the rest of the batch.
                logger.warning("Slide %d: OpenAI API error, skipping this slide. %s", slide_number, exc)
            return []

    raw_content = response.choices[0].message.content

    try:
        parsed = json.loads(raw_content)
    except (json.JSONDecodeError, TypeError) as exc:
        logger.warning("Slide %d: AI response was not valid JSON, skipping this slide. %s", slide_number, exc)
        return []

    validated_questions = _validate_response(parsed)
    if validated_questions is None:
        logger.warning("Slide %d: AI response failed schema validation, skipping this slide.", slide_number)
        return []

    return [{**question, "slide_number": slide_number} for question in validated_questions]
