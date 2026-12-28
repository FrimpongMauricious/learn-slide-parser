"""One batched Claude call that rewrites the options of give-away questions.

repair_deck() checks every question (answer_quality.question_flags), sends all
flagged ones in ONE request, and asks the model to rewrite only their options
so lengths and detail match. Each result is re-normalised and re-checked.
Questions still flagged afterwards are kept while the deck stays under
MAX_FLAGGED_SHARE flagged, and dropped beyond that (the top-up round can
replace them). If the call fails, every question is kept as it was.
"""
import json
import logging
import re
import time
from dataclasses import dataclass, field

import anthropic

from utils import question_generator as qg
from utils.answer_quality import question_flags, stem_keyword_giveaway
from utils.concurrency import ai_slot
from utils.question_normalizer import normalize_question

logger = logging.getLogger(__name__)

# The repaired correct answer must keep at least this share of the original's
# words (or the original of the new one's): a guard against the model
# swapping in a different answer.
MIN_ANSWER_OVERLAP = 0.5

REPAIR_SYSTEM_PROMPT = """You edit the answer options of multiple-choice quiz questions so the correct answer cannot be spotted from how it is written.

For each question you get the question, its correct answer, its distractors (the wrong options) and the problem found. Rewrite ONLY the options:
- Make all options similar in length (within about 25% of each other), level of detail, grammatical form and specificity. This usually means shortening the correct answer, giving the distractors comparable detail, or both.
- Keep the correct answer's meaning exactly the same and its wording close to the original. It must stay fully correct.
- Keep every distractor wrong but plausible to someone who half-understands the topic: a common misconception, a near-miss, or a true but irrelevant statement. Never make one obviously silly.
- Do not give only the correct answer qualifiers, examples, extra clauses or technical precision.
- If only the correct answer repeats a distinctive word from the question, either use that kind of wording in some distractors too or remove it from the correct answer.
- Do not put "always", "never" or "only" in the distractors alone.
- Keep the same number of distractors. Never write "All of the above", "None of the above" or options that refer to other options.

Return every question you were given, by its id."""

REPAIR_SCHEMA = {
    "type": "object",
    "properties": {
        "questions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "correct_answer": {"type": "string"},
                    "distractors": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["id", "correct_answer", "distractors"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["questions"],
    "additionalProperties": False,
}

PROBLEMS = {
    "correct-longest": "The correct answer is much longer than every distractor.",
    "correct-shortest": "The correct answer is much shorter than every distractor.",
}


@dataclass
class RepairResult:
    questions: list[dict | None]  # same order as the input; None = dropped
    flagged: int = 0
    repaired: int = 0
    dropped: int = 0
    kept_flagged: int = 0  # still flagged after repair, kept within the budget
    api_calls: int = 0
    flags: list[list[str]] = field(default_factory=list)


def _problem(question: dict, flags: list[str]) -> str:
    parts = [PROBLEMS[flag] for flag in flags if flag in PROBLEMS]
    if "stem-keyword" in flags:
        words = ", ".join(sorted(stem_keyword_giveaway(question)))
        parts.append(f"Only the correct answer repeats words from the question ({words}).")
    return " ".join(parts)


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _same_answer(original: str, new: str) -> bool:
    a, b = _words(original), _words(new)
    if not a or not b:
        return False
    return len(a & b) / min(len(a), len(b)) >= MIN_ANSWER_OVERLAP


def _call(client: anthropic.Anthropic, items: list[dict]) -> tuple[dict | None, int]:
    """The repair request with the usual transient retries. Returns (parsed JSON or None, calls)."""
    content = "Fix the options of these questions:\n" + json.dumps(items, ensure_ascii=False, indent=1)
    attempt = calls = 0
    while True:
        calls += 1
        started = time.perf_counter()
        try:
            with ai_slot():
                response = client.messages.create(
                    model=qg.MODEL,
                    max_tokens=qg.MAX_OUTPUT_TOKENS,
                    system=REPAIR_SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": content}],
                    output_config={"effort": "low", "format": {"type": "json_schema", "schema": REPAIR_SCHEMA}},
                )
            logger.info("Option repair: Claude call %d took %.2fs.", calls, time.perf_counter() - started)
            break
        except anthropic.APIError as exc:
            if (
                not qg._is_account_level_error(exc)
                and qg._is_transient_error(exc)
                and attempt < qg.MAX_TRANSIENT_RETRIES
            ):
                delay = qg._retry_delay(exc, attempt)
                attempt += 1
                logger.info("Option repair: transient Claude API error, retry %d in %.1fs. %s", attempt, delay, exc)
                time.sleep(delay)
                continue
            logger.warning("Option repair failed, keeping questions as they are: %s", exc)
            return None, calls
    if response.stop_reason in ("refusal", "max_tokens"):
        logger.warning("Option repair: stop reason %s, keeping questions as they are.", response.stop_reason)
        return None, calls
    raw = next((block.text for block in response.content if block.type == "text"), None)
    try:
        return json.loads(raw), calls
    except (json.JSONDecodeError, TypeError):
        logger.warning("Option repair: response was not valid JSON, keeping questions as they are.")
        return None, calls


def _apply(original: dict, item: dict) -> dict | None:
    """The repaired question, or None if the rewrite is unusable."""
    correct, distractors = item.get("correct_answer"), item.get("distractors")
    if not isinstance(correct, str) or not isinstance(distractors, list):
        return None
    if not all(isinstance(d, str) for d in distractors):
        return None
    if len(distractors) != len(original["options"]) - 1:
        return None
    if not _same_answer(original["correct_answer"], correct):
        return None
    repaired, _ = normalize_question({**original, "options": [correct, *distractors], "correct_answer": correct})
    return repaired


def repair_deck(client: anthropic.Anthropic, questions: list[dict], budget: int) -> RepairResult:
    """Checks, repairs (one call) and keeps/drops the deck's give-away questions."""
    flags = [question_flags(q) for q in questions]
    result = RepairResult(questions=list(questions), flags=flags)
    flagged = [i for i, f in enumerate(flags) if f]
    result.flagged = len(flagged)
    if not flagged:
        return result

    items = [
        {
            "id": i,
            "question": questions[i]["question_text"],
            "correct_answer": questions[i]["correct_answer"],
            "distractors": [o for o in questions[i]["options"] if o != questions[i]["correct_answer"]],
            "problem": _problem(questions[i], flags[i]),
        }
        for i in flagged
    ]
    logger.info("Option repair: %d flagged question(s) in one call.", len(flagged))
    # Any failure (account-level, timeout, bad output) keeps the questions as
    # they are: a repair problem must not fail the whole request.
    parsed, result.api_calls = _call(client, items)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("questions"), list):
        if parsed is not None:
            logger.warning("Option repair: response had the wrong shape, keeping questions as they are.")
        result.kept_flagged = len(flagged)
        return result

    by_id = {item.get("id"): item for item in parsed["questions"] if isinstance(item, dict)}
    still_flagged = []
    for i in flagged:
        repaired = _apply(questions[i], by_id[i]) if i in by_id else None
        if repaired is not None:
            result.questions[i] = repaired
            result.flags[i] = question_flags(repaired)
        if result.flags[i]:
            still_flagged.append(i)
        elif repaired is not None:
            result.repaired += 1

    for i in still_flagged:
        if result.kept_flagged < budget:
            result.kept_flagged += 1
        else:
            logger.warning(
                "Slide %s: dropped question %r: still a give-away after repair (%s).",
                questions[i].get("slide_number"), qg.question_start(questions[i]["question_text"]),
                ", ".join(result.flags[i]),
            )
            result.questions[i] = None
            result.dropped += 1
    return result
