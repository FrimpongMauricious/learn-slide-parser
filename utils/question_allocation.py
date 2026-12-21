"""How many questions to ask for per section, and near-duplicate detection.

Pure functions, no API calls.
"""
import math
import re

DEFAULT_TARGET_COUNT = 20
MAX_TARGET_COUNT = 50

WORDS_PER_QUESTION = 50          # a section's capacity is one question per 50 words...
MAX_QUESTIONS_PER_SECTION = 8    # ...at least 1 and at most this many

DUPLICATE_SIMILARITY = 0.8       # token-overlap above this (with the same answer) = duplicate


def section_capacity(word_count: int) -> int:
    """max(1, floor(word_count / 50)), capped at MAX_QUESTIONS_PER_SECTION."""
    return min(MAX_QUESTIONS_PER_SECTION, max(1, word_count // WORDS_PER_QUESTION))


def distribute(total: int, weights: list[int], caps: list[int]) -> list[int]:
    """Split `total` questions across sections in proportion to `weights`.

    - No section gets more than its cap; if `total` covers every cap, each
      section simply gets its cap.
    - If `total` is smaller than the number of sections, the `total` sections
      with the largest weights get 1 each (earlier section wins a tie).
    - Otherwise every section gets at least 1 and the rest is proportional
      (capped sections' share is re-spread over the others). The remainder
      after rounding down goes to the largest fractional parts.

    Sections with a cap of 0 get 0. The result always sums to
    min(total, sum(caps)).
    """
    n = len(weights)
    allocation = [0] * n
    open_ = [i for i in range(n) if caps[i] > 0]
    total = min(total, sum(caps[i] for i in open_))
    if total <= 0 or not open_:
        return allocation

    if total >= sum(caps[i] for i in open_):
        for i in open_:
            allocation[i] = caps[i]
        return allocation

    if total < len(open_):
        longest_first = sorted(open_, key=lambda i: (-weights[i], i))
        for i in longest_first[:total]:
            allocation[i] = 1
        return allocation

    # Proportional shares bounded to [1, cap]: pin sections whose share falls
    # outside the bounds, then re-spread what's left over the rest.
    shares: dict[int, float] = {}
    free = list(open_)
    remaining = float(total)
    while True:
        weight_sum = sum(max(weights[i], 1) for i in free)
        ideal = {i: remaining * max(weights[i], 1) / weight_sum for i in free}
        pinned = {i: caps[i] for i in free if ideal[i] >= caps[i]}
        if not pinned:
            pinned = {i: 1 for i in free if ideal[i] < 1}
        if not pinned:
            shares.update(ideal)
            break
        shares.update(pinned)
        remaining -= sum(pinned.values())
        free = [i for i in free if i not in pinned]
        if not free:
            break

    for i, share in shares.items():
        allocation[i] = math.floor(share)
    leftover = total - sum(allocation)
    by_fraction = sorted(
        (i for i in shares if allocation[i] < caps[i]),
        key=lambda i: (-(shares[i] - math.floor(shares[i])), -weights[i], i),
    )
    for i in by_fraction[:leftover]:
        allocation[i] += 1
    return allocation


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def token_similarity(a: str, b: str) -> float:
    """Token overlap (Jaccard) between two texts, 0..1."""
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def is_near_duplicate(question: dict, existing: list[dict]) -> bool:
    """Same correct answer and question text over DUPLICATE_SIMILARITY similar."""
    answer = question["correct_answer"].strip().lower()
    return any(
        other["correct_answer"].strip().lower() == answer
        and token_similarity(question["question_text"], other["question_text"]) > DUPLICATE_SIMILARITY
        for other in existing
    )


# --- avoiding questions already in the deck ------------------------------

MAX_AVOID_QUESTIONS = 200        # per request
MAX_AVOID_IN_PROMPT = 30         # per section prompt, for avoid questions without a slide_number


def matches_any(question_text: str, texts: list[str]) -> bool:
    """True if question_text overlaps any of texts by more than DUPLICATE_SIMILARITY."""
    return any(token_similarity(question_text, other) > DUPLICATE_SIMILARITY for other in texts)


def avoid_for_section(
    section_text: str,
    slide_number: int,
    avoid: list[tuple[str, int | None]],
    limit: int = MAX_AVOID_IN_PROMPT,
) -> list[str]:
    """The avoid questions to show in one section's prompt.

    Questions tagged with this slide_number are all included. Untagged ones
    could belong anywhere, so the `limit` that share the most words with the
    section's text are included (questions about other sections rarely do).
    Questions tagged with another slide are left out.
    """
    own = [text for text, number in avoid if number == slide_number]
    untagged = [text for text, number in avoid if number is None]
    if len(untagged) > limit:
        section_tokens = _tokens(section_text)
        ranked = sorted(
            enumerate(untagged),
            key=lambda item: (-len(_tokens(item[1]) & section_tokens), item[0]),
        )
        untagged = [text for _, text in sorted(ranked[:limit])]  # keep original order
    return own + untagged
