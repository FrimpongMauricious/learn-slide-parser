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
import re
import time
from dataclasses import dataclass, field

import anthropic
from dotenv import load_dotenv

from utils.question_normalizer import normalize_question
from utils.concurrency import ai_slot

load_dotenv()

logger = logging.getLogger(__name__)

MODEL = "claude-haiku-5-5"

MAX_OUTPUT_TOKENS = 16000

# Slides with fewer words than this (title slides, "THANK YOU" slides, etc.)
# are skipped rather than forced into a question.
MIN_WORDS_FOR_QUESTIONS = 15

# The number of questions per section is decided by the caller (see
# utils/question_allocation.py), passed to the model, and enforced in code.

# Questions that refer to the source document instead of the subject don't
# make sense on their own, so they're dropped. Word boundaries keep e.g.
# "the textbook" or "the slider" from matching.
DOCUMENT_REFERENCE_PHRASES = (
    "the slide", "the slides", "the notes", "the text", "the document",
    "the diagram", "the figure", "the flowchart", "the passage", "the lecture",
    "the above", "this section", "mentioned in", "the image", "the images",
)
_DOCUMENT_REFERENCE_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(p) for p in DOCUMENT_REFERENCE_PHRASES) + r")\b",
    re.IGNORECASE,
)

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

You will be given the text of one section of a lecture document (a slide or a page).

When to write questions:
- By default, write questions. The user message says how many to write for each section ("Write at most K questions"): write K when the content supports that many distinct questions, fewer only if it doesn't, and never more than K. Do this for any section that explains a concept, process, definition, algorithm, comparison, cause and effect, or worked example, even if it is short or written as notes.
- If a section mixes administrative text with real content (for example, an exam question that also explains an algorithm, or a heading followed by an explanation), ignore the administrative part and write questions about the content.
- Return an empty "questions" list ONLY when the whole section is clearly administrative: a title or cover page, student names and ID numbers, a table of contents, references or bibliography, acknowledgements, a "thank you" page, or nothing but mark allocations. When unsure, write questions.

What to test:
- Understanding of the subject: what things are, how and why they work, how they compare, what happens in a given case, and applying an idea to a new example.
- The correct answer must be stated in or follow directly from the section's text. Do not rely on outside facts.

Never write questions about:
- Mark allocations, question numbers, slide or page numbers.
- Labels of figures, flowcharts or diagrams.
- People's names, dates or years, references or citations.

Figures: a section may contain descriptions of its figures, written as "[Figure: ...]". You may write questions about what a figure description explains (relationships, steps, trends, comparisons), asked as questions about the subject itself.

Every question must make sense on its own, in both the question and its options. Never write "the slide", "the slides", "the notes", "the text", "the document", "the diagram", "the figure", "the image", "the images", "the flowchart", "the passage", "the lecture", "the above", "this section" or "mentioned in"; ask about the subject directly.

Answer options:
- Exactly 4 options, exactly one of them correct. "correct_answer" must exactly match one option string.
- All options for a question must be similar in length (within about 25% of each other) and in level of detail, grammatical form and specificity.
- Distractors must be plausible to someone who half-understands the topic: common misconceptions, near-misses, or true but irrelevant statements, drawn from the same domain. Never obviously silly.
- The correct answer must not be the only option with qualifiers, examples, extra clauses or technical precision; give the distractors the same.
- No grammatical give-aways: the stem's "a"/"an" or singular/plural must fit every option, not just the correct one. Do not let only the correct answer repeat words from the question.
- Do not put absolute words ("always", "never", "only") in the distractors alone.
- Never use options that refer to other options: no "All of the above", "None of the above", "All of these", "Both A and B", "Neither A nor B" or "A and C only".

Also give each question a "difficulty" of "easy", "medium" or "hard", and a short "topic_tag" naming the subject concept.

"reason": if "questions" is empty, give one short sentence saying which administrative category the section falls into. If you wrote questions, set "reason" to an empty string.
"""

# Enforced by the API via structured outputs, so the response is always
# parseable JSON in this shape. Field types are still checked by
# _validate_response; option counts and correct_answer-in-options per question
# by utils.question_normalizer.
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
        },
        # Filled only when "questions" is empty: why the model saw nothing to
        # quiz on. Logged, never returned to API clients.
        "reason": {"type": "string"},
    },
    "required": ["questions", "reason"],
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
    api_calls: int = 0  # Claude requests made for this slide, retries included
    dropped_invalid: int = 0  # questions dropped by normalize_question (bad options/answer)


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
    """Validate the structure of the parsed AI response.

    Returns the list of question dicts if every question has the right fields
    and types (an empty list is valid: the model returns it for slides with
    nothing teachable), or None if the structure is malformed — in which case
    the caller drops the whole slide's questions, since a response that ignores
    the schema shouldn't be trusted piecemeal. Option counts, duplicates and
    whether correct_answer matches an option are checked per question by
    normalize_question, which drops only the bad question.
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
        if not isinstance(options, list) or not all(isinstance(option, str) for option in options):
            return None

        if not isinstance(question.get("correct_answer"), str):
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


def question_start(text: str, length: int = 40) -> str:
    """The first few words of a question, for logs that shouldn't carry the full text."""
    text = " ".join(text.split())
    return text if len(text) <= length else text[:length].rstrip() + "..."


def _document_reference(question: dict) -> str | None:
    """The first document-referencing phrase in the question or its options, if any."""
    for field_text in [question["question_text"], *question["options"]]:
        match = _DOCUMENT_REFERENCE_RE.search(field_text)
        if match:
            return match.group(0)
    return None



AVOID_INSTRUCTION = (
    "These questions already exist. Write NEW questions that test different facts or ideas, "
    "or test the same ideas from a different angle. Do not repeat or rephrase them."
)


def _user_message(text: str, max_questions: int, avoid_questions: list[str] | None) -> str:
    word_count = len(text.split())
    plural = "question" if max_questions == 1 else "questions"
    if not avoid_questions:
        return f"{text}\n\n[This section is {word_count} words long. Write at most {max_questions} {plural}.]"
    existing = "\n".join(f"- {question}" for question in avoid_questions)
    return (
        f"{text}\n\n[This section is {word_count} words long.\nExisting questions:\n{existing}\n"
        f"{AVOID_INSTRUCTION} Write at most {max_questions} NEW {plural}.]"
    )


def generate_questions_for_slide(
    client: anthropic.Anthropic,
    slide_number: int,
    text: str,
    max_questions: int,
    avoid_questions: list[str] | None = None,
) -> SlideResult:
    """Generate and validate up to `max_questions` MCQs for a single slide's text.

    With `avoid_questions` (questions already in the deck, and in a top-up
    round the ones already generated), the model is shown those question
    texts and asked for new ones only. Safe to call from several
    threads at once with the same client.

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

    content = _user_message(text, max_questions, avoid_questions)

    attempt = 0
    api_calls = 0
    while True:
        api_calls += 1
        started = time.perf_counter()
        try:
            with ai_slot():
                response = client.messages.create(
                    model=MODEL,
                    max_tokens=MAX_OUTPUT_TOKENS,
                    system=SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": content}],
                    output_config={
                        "effort": "medium",
                        "format": {"type": "json_schema", "schema": QUESTIONS_SCHEMA},
                    },
                )
            logger.info(
                "Slide %d: Claude call %d took %.2fs.", slide_number, api_calls, time.perf_counter() - started
            )
            break
        except anthropic.APIError as exc:
            logger.info(
                "Slide %d: Claude call %d failed after %.2fs.",
                slide_number, api_calls, time.perf_counter() - started,
            )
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
            return SlideResult(TRANSIENT_FAILURE if transient else FAILED, api_calls=api_calls)

    if response.stop_reason == "refusal":
        logger.warning("Slide %d: model declined this slide, skipping it.", slide_number)
        return SlideResult(REFUSED, api_calls=api_calls)
    if response.stop_reason == "max_tokens":
        logger.warning("Slide %d: response hit max_tokens, skipping this slide.", slide_number)
        return SlideResult(FAILED, api_calls=api_calls)

    raw_content = next((block.text for block in response.content if block.type == "text"), None)

    try:
        parsed = json.loads(raw_content)
    except (json.JSONDecodeError, TypeError) as exc:
        logger.warning("Slide %d: AI response was not valid JSON, skipping this slide. %s", slide_number, exc)
        return SlideResult(FAILED, api_calls=api_calls)

    validated_questions = _validate_response(parsed)
    if validated_questions is None:
        logger.warning("Slide %d: AI response failed schema validation, skipping this slide.", slide_number)
        return SlideResult(FAILED, api_calls=api_calls)

    # Make correct_answer exactly one of the options; drop questions where
    # that's impossible or the options are unusable. The top-up round can
    # replace them.
    normalized_questions = []
    dropped_invalid = 0
    for question in validated_questions:
        normalized, problem = normalize_question(question)
        if normalized is None:
            dropped_invalid += 1
            logger.warning(
                "Slide %d: dropped question %r (%s).",
                slide_number, question_start(question["question_text"]), problem,
            )
        else:
            normalized_questions.append(normalized)

    # Drop questions that refer to the document rather than the subject.
    kept_questions = []
    for question in normalized_questions:
        phrase = _document_reference(question)
        if phrase:
            logger.warning(
                "Slide %d: dropped question referring to the document (%r): %s",
                slide_number, phrase, question["question_text"],
            )
        else:
            kept_questions.append(question)

    # Per-section limit (this section's allocation): keep the first valid
    # ones, in the model's order.
    if len(kept_questions) > max_questions:
        logger.info(
            "Slide %d: model returned %d usable questions; keeping the first %d.",
            slide_number, len(kept_questions), max_questions,
        )
        kept_questions = kept_questions[:max_questions]

    if not validated_questions:
        reason = parsed.get("reason") if isinstance(parsed.get("reason"), str) else ""
        logger.info(
            "Slide %d: model returned no questions. Reason: %s",
            slide_number, reason.strip() or "(none given)",
        )

    # Options stay in the model's order here; the deck-level balanced
    # shuffle in utils.answer_quality sets the final positions.
    return SlideResult(
        SUCCEEDED,
        [{**question, "slide_number": slide_number} for question in kept_questions],
        api_calls=api_calls,
        dropped_invalid=dropped_invalid,
    )
