"""Normalises a generated question so correct_answer is exactly one of its options.

normalize_question() returns (question, None) with cleaned options and a
correct_answer equal to one option's exact text, or (None, reason) when the
question can't be trusted and should be dropped.

correct_answer is resolved in this order, using the first step that finds
exactly one option (a step that matches several options is skipped):
1. exact match;
2. case-insensitive match;
3. a bare letter label ("B", "b)", "(c)", "C.", "Option C") -> option by position;
4. a letter label followed by the option text ("B. Paris", "(b) Paris"). The
   text must match an option, and the letter must point at that same option;
   if they disagree the answer is ambiguous and the question is dropped.
"""
import re

MIN_OPTIONS = 2
MAX_OPTIONS = 6
LABELS = "abcdef"  # labels A-F, limited to the question's option count

_SPACES = re.compile(r"\s+")
_LETTER = rf"[{LABELS}]"
_BARE_LABEL = re.compile(rf"^(?:option\s*)?\(?({_LETTER})\)?[.):]?$", re.IGNORECASE)
_LABELLED_TEXT = re.compile(
    rf"^(?:option\s*)?(?:\(({_LETTER})\)|({_LETTER})\s*[.):\-])\s*(.+)$",
    re.IGNORECASE,
)


def clean(text: str) -> str:
    """Trims and collapses inner runs of whitespace to single spaces."""
    return _SPACES.sub(" ", text).strip()


def _unique(indexes: list[int]) -> int | None:
    return indexes[0] if len(indexes) == 1 else None


def _case_insensitive(answer: str, options: list[str]) -> int | None:
    folded = answer.casefold()
    return _unique([i for i, option in enumerate(options) if option.casefold() == folded])


def _letter_index(letter: str, options: list[str]) -> int | None:
    index = LABELS.index(letter.lower())
    return index if index < len(options) else None


def resolve_answer(answer: str, options: list[str]) -> int | None:
    """Index of the option correct_answer refers to, or None. Inputs already cleaned."""
    if answer in options:
        return options.index(answer)  # options are unique by now

    index = _case_insensitive(answer, options)
    if index is not None:
        return index

    match = _BARE_LABEL.match(answer)
    if match:
        index = _letter_index(match.group(1), options)
        if index is not None:
            return index

    match = _LABELLED_TEXT.match(answer)
    if match:
        letter = match.group(1) or match.group(2)
        text_index = _case_insensitive(clean(match.group(3)), options)
        if text_index is not None and text_index == _letter_index(letter, options):
            return text_index

    return None


def normalize_question(question: dict) -> tuple[dict | None, str | None]:
    """Cleans options/correct_answer; returns (question, None) or (None, reason to drop)."""
    options = [clean(option) for option in question["options"]]
    answer = clean(question["correct_answer"])

    if not MIN_OPTIONS <= len(options) <= MAX_OPTIONS:
        return None, f"{len(options)} options (need {MIN_OPTIONS}-{MAX_OPTIONS})"
    if any(not option for option in options):
        return None, "an empty option"
    if len(set(options)) != len(options):
        return None, "duplicate options"

    index = resolve_answer(answer, options)
    if index is None:
        return None, "correct_answer matches no option"
    return {**question, "options": options, "correct_answer": options[index]}, None
