"""Generates multiple-choice questions from slide text using the Claude API.

Each slide's text is sent to the model independently: one bad or rate-limited
slide should never take down the rest of the batch, so every API/JSON/schema
failure here is caught, logged, and turned into "no questions for this slide"
rather than an exception that propagates up.

The one exception is account-level failures (invalid API key, billing problem,
spend limit reached, model not found): those affect every slide identically, so they raise
AIServiceUnavailableError immediately instead of being retried per slide.
"""
import json
import logging
import os
import random
import time
from dataclasses import dataclass, field

import anthropic
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

MODEL = "claude-haiku-5-5"

MAX_OUTPUT_TOKENS = 16000

# Slides with fewer words than this (title slides, "THANK YOU" slides, etc.)
# are skipped rather than forced into a question.
MIN_WORDS_FOR_QUESTIONS = 15

VALID_DIFFICULTIES = {"easy", "medium", "hard"}

# Error types / codes that mean the account itself can't serve requests (as
# opposed to a transient per-minute rate limit). Retrying them is pointless,
# so they abort the whole batch.
ACCOUNT_LEVEL_ERROR_TYPES = {
    "authentication_error",
    "billing_error",
    "permission_error",
    "not_found_error",  # model not found / not available to this account
}
ACCOUNT_LEVEL_ERROR_CODES = {"enforced_spend_limit_reached"}

# The SDK's own retries are disabled (max_retries=0 on the client) so that
# account-level errors fail instantly; transient errors are retried here
# instead, matching the SDK's default of 2 retries.
MAX_TRANSIENT_RETRIES = 2
MAX_RETRY_DELAY_SECONDS = 8.0

SYSTEM_PROMPT = """You write multiple-choice quiz questions that check whether a student understands the subject matter of a lecture.

You will be given the text extracted from a single lecture slide. Write 0 to 3 questions about the concepts it teaches.

What to test:
- Only understanding of the subject itself: concepts, definitions, relationships, cause and effect, processes and their steps, comparisons, and applying an idea to a situation.
- Every fact a question relies on, and the correct answer itself, must be stated in or directly follow from the slide text. Do not add outside facts, and do not ask about something the text does not say.

What NOT to test (write no question about any of these):
- Mark allocations, exam or assignment structure, question numbers, submission details.
- Labels of figures, flowcharts or diagrams; slide titles or headings.
- Who wrote or said something, people's names, dates or years, references or citations.
- Anything that only makes sense while looking at the slide.

Every question must stand on its own for someone who has never seen the slide. Never write "the slide", "the text", "the passage", "the flowchart", "the diagram", "the figure" or "the document"; ask about the subject directly.

If the slide is administrative (title page, agenda or outline, marking scheme, references, thank-you or contact page) or teaches no concept, return {"questions": []}.

Answer options:
- Exactly 4 options, exactly one of them correct. "correct_answer" must exactly match one option string.
- Distractors must be plausible to a student who has not mastered the topic: drawn from the same domain, and similar to the correct answer in length, grammatical form and level of detail.
- The correct answer must not stand out. It must not usually be the longest, most detailed or most qualified option; vary which option is longest from question to question.
- No "all of the above" or "none of the above".

Also give each question a "difficulty" of "easy", "medium" or "hard", and a short "topic_tag" naming the subject concept (not the slide title).
"""

# Enforced by the API via structured outputs, so the response is always
# parseable JSON in this shape. Counts (1-3 questions, 4 options) and
# correct_answer-in-options are still checked by _validate_response.
QUESTIONS_SCHEMA = {
    "type": "object",
    "properties": {
        "questions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question_text": {"type": "string"},
                    "options": {"type": "array", "items": {"type": "string"}},
                    "correct_answer": {"type": "string"},
                    "difficulty": {"type": "string", "enum": ["easy", "medium", "hard"]},
                    "topic_tag": {"type": "string"},
                },
                "required": ["question_text", "options", "correct_answer", "difficulty", "topic_tag"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["questions"],
    "additionalProperties": False,
}


class AIServiceUnavailableError(Exception):
    """The Claude account can't serve any request (bad key, billing, spend cap).

    Raised instead of returning [] so callers can stop the whole batch and
    report the outage, rather than mistaking it for "no content".
    """


# Per-slide outcomes reported by generate_questions_for_slide.
SUCCEEDED = "succeeded"                  # valid questions returned
SKIPPED_SHORT = "skipped_short"          # too little text; never sent to Claude
REFUSED = "refused"                      # Claude declined the slide
TRANSIENT_FAILURE = "transient_failure"  # connection/timeout/overload/rate limit/5xx, after retries
FAILED = "failed"                        # other API error, truncation, invalid JSON/schema


@dataclass
class SlideResult:
    status: str
    questions: list[dict] = field(default_factory=list)


def get_ai_client() -> anthropic.Anthropic:
    """Build the Claude client from the configured API key.

    Raises:
        RuntimeError: if ANTHROPIC_API_KEY isn't set. This is a config problem
            (not a per-slide transient failure), so callers should treat it
            as fatal for the whole request rather than skipping and retrying.
    """
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and fill in "
            "your key, or export it as an environment variable."
        )
    # max_retries=0: the SDK would otherwise retry every 429 (including a
    # reached spend limit) with backoff, burning seconds per slide on a dead
    # account. Transient errors are retried in generate_questions_for_slide.
    return anthropic.Anthropic(api_key=api_key, max_retries=0)


def should_skip_slide(text: str) -> bool:
    """True for slides too short to meaningfully quiz on."""
    return len(text.split()) < MIN_WORDS_FOR_QUESTIONS


def _error_code(exc: anthropic.APIStatusError) -> str | None:
    """The stable error.details.error_code, if the API sent one."""
    code = getattr(exc, "error_code", None)
    if code:
        return code
    body = exc.body if isinstance(exc.body, dict) else {}
    error = body.get("error", body)
    details = error.get("details") if isinstance(error, dict) else None
    return details.get("error_code") if isinstance(details, dict) else None


def _is_account_level_error(exc: anthropic.APIError) -> bool:
    """True for errors that mean the account or configuration is unusable."""
    # NotFoundError (404 not_found_error): the configured MODEL doesn't exist
    # or isn't available to this account, so every slide would fail the same way.
    if isinstance(
        exc,
        (anthropic.AuthenticationError, anthropic.PermissionDeniedError, anthropic.NotFoundError),
    ):
        return True
    if isinstance(exc, anthropic.APIStatusError):
        return exc.type in ACCOUNT_LEVEL_ERROR_TYPES or _error_code(exc) in ACCOUNT_LEVEL_ERROR_CODES
    return False


def _is_transient_error(exc: anthropic.APIError) -> bool:
    """Rate limits, overload, server errors, and network failures/timeouts."""
    return isinstance(
        exc, (anthropic.RateLimitError, anthropic.InternalServerError, anthropic.APIConnectionError)
    )


def _retry_delay(exc: anthropic.APIError, attempt: int) -> float:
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
    well-formed (an empty list is valid: the model returns it for slides with
    nothing teachable), or None if any part of the response is malformed — in which
    case the caller drops the whole slide's questions rather than picking out
    the valid ones, since a partially-malformed response suggests the model
    didn't follow the schema and shouldn't be trusted piecemeal.
    """
    if not isinstance(parsed, dict):
        return None

    questions = parsed.get("questions")
    if not isinstance(questions, list):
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


def _shuffle_options(question: dict) -> dict:
    """Return a copy of the question with its options in random order.

    Models tend to put the correct answer in the same position; shuffling in
    code removes that bias. correct_answer is the option's text, so it still
    matches after shuffling.
    """
    options = list(question["options"])
    random.shuffle(options)
    return {**question, "options": options}


def generate_questions_for_slide(client: anthropic.Anthropic, slide_number: int, text: str) -> SlideResult:
    """Generate and validate MCQs for a single slide's text.

    Returns a SlideResult. On SUCCEEDED, .questions holds the validated
    question dicts, each tagged with "slide_number". Every other status
    (skipped for too little content, refused, transient or other API failure,
    truncated or invalid response) is logged and has no questions; the status
    lets the caller tell "nothing to quiz on" apart from "the AI is down".

    Raises:
        AIServiceUnavailableError: on account-level failures (invalid key,
            billing problem, spend limit reached, model not found). These are not retried and
            the caller should stop processing further slides.
    """
    if should_skip_slide(text):
        logger.info("Slide %d: skipped (too little content to quiz on).", slide_number)
        return SlideResult(SKIPPED_SHORT)

    attempt = 0
    while True:
        try:
            response = client.messages.create(
                model=MODEL,
                max_tokens=MAX_OUTPUT_TOKENS,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": text}],
                output_config={
                    "effort": "medium",
                    "format": {"type": "json_schema", "schema": QUESTIONS_SCHEMA},
                },
            )
            break
        except anthropic.APIError as exc:
            if _is_account_level_error(exc):
                # Same failure for every slide: don't retry, don't continue.
                raise AIServiceUnavailableError(
                    f"Claude account-level error on slide {slide_number}: {exc}"
                ) from exc

            transient = _is_transient_error(exc)
            if transient and attempt < MAX_TRANSIENT_RETRIES:
                delay = _retry_delay(exc, attempt)
                attempt += 1
                logger.info(
                    "Slide %d: transient Claude API error, retry %d/%d in %.1fs. %s",
                    slide_number, attempt, MAX_TRANSIENT_RETRIES, delay, exc,
                )
                time.sleep(delay)
                continue

            if isinstance(exc, anthropic.RateLimitError):
                logger.warning("Slide %d: Claude rate limit hit, skipping this slide. %s", slide_number, exc)
            elif isinstance(exc, anthropic.APITimeoutError):
                logger.warning("Slide %d: Claude request timed out, skipping this slide. %s", slide_number, exc)
            else:
                # Catch-all for any other API error (server errors, bad
                # request, etc.) so a single slide's failure can't take down
                # the rest of the batch.
                logger.warning("Slide %d: Claude API error, skipping this slide. %s", slide_number, exc)
            return SlideResult(TRANSIENT_FAILURE if transient else FAILED)

    if response.stop_reason == "refusal":
        logger.warning("Slide %d: model declined this slide, skipping it.", slide_number)
        return SlideResult(REFUSED)
    if response.stop_reason == "max_tokens":
        logger.warning("Slide %d: response hit max_tokens, skipping this slide.", slide_number)
        return SlideResult(FAILED)

    raw_content = next((block.text for block in response.content if block.type == "text"), None)

    try:
        parsed = json.loads(raw_content)
    except (json.JSONDecodeError, TypeError) as exc:
        logger.warning("Slide %d: AI response was not valid JSON, skipping this slide. %s", slide_number, exc)
        return SlideResult(FAILED)

    validated_questions = _validate_response(parsed)
    if validated_questions is None:
        logger.warning("Slide %d: AI response failed schema validation, skipping this slide.", slide_number)
        return SlideResult(FAILED)

    if not validated_questions:
        logger.info("Slide %d: model found nothing teachable on this slide.", slide_number)

    return SlideResult(
        SUCCEEDED,
        [
            {**_shuffle_options(question), "slide_number": slide_number}
            for question in validated_questions
        ],
    )
