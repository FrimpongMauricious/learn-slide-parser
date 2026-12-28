"""Answer-bias checks for a deck of generated MCQs.

Two biases let a student beat chance without knowing the subject: the correct
answer being the longest (or much shortest) option, and it sitting at a fixed
letter. This module:

- flags give-away questions (question_flags): correct answer much longer or
  much shorter than every distractor, or the only option that repeats a
  distinctive word from the question;
- places correct answers so letters are balanced across the deck
  (arrange_deck), except for questions whose options refer to each other
  (kept in order) or are all numbers (sorted ascending);
- measures the deck for logging (deck_stats).

Questions here are already normalised: options cleaned and unique, and
correct_answer exactly equal to one option.
"""
import math
import random
import re
from collections import Counter

LETTERS = "ABCDEF"

# Length give-away: correct answer longer than the longest distractor (or
# shorter than the shortest) by more than BOTH of these.
LENGTH_RATIO = 1.3
LENGTH_MIN_CHARS = 12

# Positions: at most this many questions in a row with the correct answer at
# the same letter.
MAX_SAME_POSITION_RUN = 3
MAX_ARRANGE_ATTEMPTS = 500

# Still-flagged questions (after repair) are kept only while they stay under
# this share of the deck.
MAX_FLAGGED_SHARE = 0.2

SEED: int | None = None  # tests set this for deterministic shuffles


def request_rng(seed: int | None = None) -> random.Random:
    """A per-request random generator; seeded from SEED (tests) or the OS."""
    return random.Random(seed if seed is not None else SEED)


def flagged_budget(deck_size: int) -> int:
    """Most still-flagged questions a deck can keep while staying under MAX_FLAGGED_SHARE."""
    return max(0, math.ceil(deck_size * MAX_FLAGGED_SHARE) - 1)


# --- give-away checks ----------------------------------------------------

STOPWORDS = {
    "about", "above", "after", "again", "also", "another", "answer", "because", "been", "before",
    "being", "best", "between", "both", "called", "could", "correct", "describe", "describes",
    "does", "doing", "during", "each", "example", "explain", "false", "following", "from", "have",
    "having", "here", "however", "incorrect", "into", "itself", "just", "known", "likely", "main",
    "mainly", "many", "more", "most", "much", "must", "only", "option", "options", "other", "over",
    "primarily", "primary", "refer", "refers", "same", "should", "some", "statement", "such",
    "term", "than", "that", "their", "them", "then", "there", "these", "they", "this", "those",
    "through", "true", "under", "until", "used", "uses", "using", "very", "what", "when", "where",
    "whereas", "which", "while", "whose", "will", "with", "within", "without", "would", "your",
}


def _keywords(text: str) -> set[str]:
    """Distinctive words: 4+ letters, not a stopword, trailing plural "s" removed."""
    words = set()
    for word in re.findall(r"[a-z]+", text.lower()):
        if len(word) < 4 or word in STOPWORDS:
            continue
        if word.endswith("s") and not word.endswith("ss") and len(word) > 4:
            word = word[:-1]
        words.add(word)
    return words


def _distractors(question: dict) -> list[str]:
    return [option for option in question["options"] if option != question["correct_answer"]]


def length_flag(question: dict) -> str | None:
    """'correct-longest' / 'correct-shortest' when the correct answer's length gives it away."""
    correct = len(question["correct_answer"].strip())
    lengths = [len(option.strip()) for option in _distractors(question)]
    if not lengths:
        return None
    longest, shortest = max(lengths), min(lengths)
    if correct > longest * LENGTH_RATIO and correct - longest > LENGTH_MIN_CHARS:
        return "correct-longest"
    if shortest > correct * LENGTH_RATIO and shortest - correct > LENGTH_MIN_CHARS:
        return "correct-shortest"
    return None


def stem_keyword_giveaway(question: dict) -> set[str]:
    """Stem words repeated by the correct answer when no distractor repeats any stem word."""
    stem = _keywords(question["question_text"])
    shared = stem & _keywords(question["correct_answer"])
    if not shared:
        return set()
    if any(stem & _keywords(option) for option in _distractors(question)):
        return set()
    return shared


def question_flags(question: dict) -> list[str]:
    flags = []
    length = length_flag(question)
    if length:
        flags.append(length)
    if stem_keyword_giveaway(question):
        flags.append("stem-keyword")
    return flags


def is_correct_longest(question: dict) -> bool:
    """Correct answer strictly longer than every distractor (chance: 1 in option count)."""
    correct = len(question["correct_answer"].strip())
    return all(correct > len(option.strip()) for option in _distractors(question))


# --- exceptions to the balanced shuffle -----------------------------------

_LABEL = r"\(?[a-f]\)?"
_REFERS_TO_OPTIONS = re.compile(
    r"\b(?:all|none|both|neither) of (?:the )?(?:above|these|those|the options|the above)\b"
    rf"|\bboth\s+(?:options?\s+)?{_LABEL}\s+and\s+{_LABEL}(?=$|[\s.,;:!?])"
    rf"|\bneither\s+(?:options?\s+)?{_LABEL}\s+nor\s+{_LABEL}(?=$|[\s.,;:!?])"
    rf"|^(?:options?\s+)?{_LABEL}(?:\s*,\s*{_LABEL})*\s*(?:,\s*)?(?:and|or|&)\s+{_LABEL}(?:\s+only)?\.?$",
    re.IGNORECASE,
)

_NUMBER = r"[-+\u2212]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_NUMERIC_OPTION = re.compile(
    rf"^(?P<prefix>[~\u2248<>\u2264\u2265$\u00a3\u20ac]|about|approximately|approx\.)?\s*"
    rf"(?P<low>{_NUMBER})"
    rf"(?:\s*(?:-|\u2013|\u2014|to)\s*[$\u00a3\u20ac]?\s*(?P<high>{_NUMBER}))?"
    r"\s*(?P<unit>%|[A-Za-z\u00b5\u00b0\u00b2\u00b3/][A-Za-z\u00b5\u00b0\u00b2\u00b3/ .]{0,15})?$",
    re.IGNORECASE,
)


def refers_to_other_options(question: dict) -> bool:
    """'All of the above', 'None of these', 'Both A and B', 'A and C only', ..."""
    return any(_REFERS_TO_OPTIONS.search(option) for option in question["options"])


def _number(text: str) -> float:
    return float(text.replace(",", "").replace("\u2212", "-"))


def numeric_sort_key(option: str) -> tuple[str, str, float, float] | None:
    match = _NUMERIC_OPTION.match(option.strip())
    if not match:
        return None
    low = _number(match.group("low"))
    high = _number(match.group("high")) if match.group("high") else low
    unit = (match.group("unit") or "").strip().lower()
    return (match.group("prefix") or "").lower(), unit, low, high


def sorted_numeric_options(question: dict) -> list[str] | None:
    """Options sorted ascending if they are all numbers/years/quantities/ranges with the same unit."""
    keys = [numeric_sort_key(option) for option in question["options"]]
    if any(key is None for key in keys):
        return None
    if len({key[1] for key in keys}) != 1:  # mixed units ("500 g" vs "1 kg"): no meaningful order
        return None
    order = sorted(range(len(keys)), key=lambda i: (keys[i][2], keys[i][3]))
    return [question["options"][i] for i in order]


# --- balanced positions ---------------------------------------------------

def _max_run(positions: list[int]) -> int:
    longest = run = 0
    previous = None
    for position in positions:
        run = run + 1 if position == previous else 1
        previous = position
        longest = max(longest, run)
    return longest


def _looks_patterned(positions: list[int], counts: list[int]) -> bool:
    """A visible pattern over 6 questions with the same option count (n >= 3):
    a constant step (ABCDAB, DCBADC) or a strict alternation (ABABAB)."""
    window = 6
    for start in range(len(positions) - window + 1):
        n = counts[start]
        if n < 3 or any(count != n for count in counts[start:start + window]):
            continue
        part = positions[start:start + window]
        steps = {(b - a) % n for a, b in zip(part, part[1:])}
        if len(steps) == 1 and 0 not in steps:
            return True
        if part[0] != part[1] and all(part[i] == part[i + 2] for i in range(window - 2)):
            return True
    return False


def assign_positions(counts: list[int], fixed: list[int | None], rng: random.Random) -> list[int]:
    """Correct-answer position for every question in deck order.

    fixed[i] is an exception's own position (kept as is); the others get
    positions balanced per option count: a cycle through 0..n-1 (from a random
    start, so no letter always gets the remainder), shuffled. Reshuffled until
    no letter repeats more than MAX_SAME_POSITION_RUN times in a row and there
    is no visible pattern; the best attempt is used if none passes.
    """
    groups: dict[int, list[int]] = {}
    for i, (count, position) in enumerate(zip(counts, fixed)):
        if position is None:
            groups.setdefault(count, []).append(i)

    best, best_score = None, None
    for _ in range(MAX_ARRANGE_ATTEMPTS):
        positions = list(fixed)
        for n, indexes in groups.items():
            start = rng.randrange(n)
            cycle = [(start + k) % n for k in range(len(indexes))]
            rng.shuffle(cycle)
            for i, position in zip(indexes, cycle):
                positions[i] = position
        score = (max(0, _max_run(positions) - MAX_SAME_POSITION_RUN), _looks_patterned(positions, counts))
        if score == (0, False):
            return positions
        if best_score is None or score < best_score:
            best, best_score = positions, score
    return best


def place_answer(question: dict, position: int, rng: random.Random) -> dict:
    """Correct answer at `position`, the distractors shuffled into the other slots."""
    distractors = _distractors(question)
    rng.shuffle(distractors)
    options = distractors[:position] + [question["correct_answer"]] + distractors[position:]
    return {**question, "options": options}


def arrange_deck(questions: list[dict], rng: random.Random) -> tuple[list[dict], dict]:
    """Reorders every question's options; returns (questions, {"kept_order": n, "sorted": n})."""
    counts, fixed, arranged = [], [], []
    exceptions = Counter()
    for question in questions:
        if refers_to_other_options(question):
            exceptions["kept_order"] += 1
            options = question["options"]
        else:
            options = sorted_numeric_options(question)
            if options is not None:
                exceptions["sorted"] += 1
        if options is None:
            fixed.append(None)
            arranged.append(question)
        else:
            fixed.append(options.index(question["correct_answer"]))
            arranged.append({**question, "options": options})
        counts.append(len(question["options"]))

    positions = assign_positions(counts, fixed, rng)
    result = [
        question if fixed[i] is not None else place_answer(question, positions[i], rng)
        for i, question in enumerate(arranged)
    ]
    return result, {"kept_order": exceptions["kept_order"], "sorted": exceptions["sorted"]}


# --- measurement ------------------------------------------------------------

def position_counts(questions: list[dict]) -> dict[str, int]:
    """{"A": 5, "B": 5, ...} for the letters used by the deck's largest question."""
    letters = LETTERS[:max((len(q["options"]) for q in questions), default=0)]
    counts = Counter(LETTERS[q["options"].index(q["correct_answer"])] for q in questions)
    return {letter: counts.get(letter, 0) for letter in letters}


def correct_longest_rate(questions: list[dict]) -> tuple[int, int]:
    return sum(is_correct_longest(q) for q in questions), len(questions)


def format_stats(positions: dict[str, int], before: tuple[int, int], after: tuple[int, int],
                 flagged: int, repaired: int, dropped: int, exceptions: dict) -> str:
    def rate(pair):
        hits, total = pair
        return f"{round(100 * hits / total) if total else 0}% ({hits}/{total})"

    return (
        "Answer balance: correct positions {" + ", ".join(f"{k}: {v}" for k, v in positions.items()) + "}; "
        f"correct-longest {rate(before)} as generated -> {rate(after)} returned; "
        f"flagged {flagged}, repaired {repaired}, dropped {dropped}; "
        f"exceptions {exceptions['kept_order'] + exceptions['sorted']} "
        f"({exceptions['kept_order']} kept order, {exceptions['sorted']} sorted)."
    )
