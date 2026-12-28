"""Answer-bias fixes: balanced positions, exceptions, length/keyword flags, batched repair.

Mocked: fake model outputs, no real API calls.
"""
import json
import logging
import random
import re
import threading
from collections import Counter
from unittest.mock import MagicMock

import anthropic
import httpx2
import pytest

from test_target_count import _post, api  # noqa: F401
from utils import answer_quality as aq
from utils.answer_quality import (
    arrange_deck,
    assign_positions,
    flagged_budget,
    length_flag,
    position_counts,
    question_flags,
    refers_to_other_options,
    sorted_numeric_options,
    stem_keyword_giveaway,
)
from utils.option_repair import REPAIR_SYSTEM_PROMPT

REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


def _q(correct, distractors, text="Which process releases energy from glucose in cells?"):
    return {"question_text": text, "options": [correct, *distractors], "correct_answer": correct,
            "difficulty": "medium", "topic_tag": "t", "slide_number": 1}


def _plain(n, options=4):
    words = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot"]
    return _q(f"right {n}", [f"{w} {n}" for w in words[1:options]], text=f"Question number {n}?")


def _letters(questions):
    return [q["options"].index(q["correct_answer"]) for q in questions]


def _max_run(seq):
    return max(len(list(g)) for g in __import__("itertools").groupby(seq)) if seq else 0


# --- A. balanced positions --------------------------------------------------

@pytest.mark.parametrize("size", [20, 50])
@pytest.mark.parametrize("seed", range(25))
def test_positions_balanced_within_one_and_no_long_runs(size, seed):
    questions, _ = arrange_deck([_plain(i) for i in range(size)], random.Random(seed))
    counts = Counter(_letters(questions))
    assert set(counts) == {0, 1, 2, 3}
    assert max(counts.values()) - min(counts.values()) <= 1
    assert _max_run(_letters(questions)) <= aq.MAX_SAME_POSITION_RUN
    assert not aq._looks_patterned(_letters(questions), [4] * size)


def test_twenty_questions_give_five_per_letter():
    questions, _ = arrange_deck([_plain(i) for i in range(20)], random.Random(3))
    assert position_counts(questions) == {"A": 5, "B": 5, "C": 5, "D": 5}


def test_remainder_does_not_always_favour_a():
    # 21 questions: one letter gets 6. Over many requests it must not always be A.
    extra = Counter()
    for seed in range(40):
        counts = Counter(_letters(arrange_deck([_plain(i) for i in range(21)], random.Random(seed))[0]))
        extra[max(counts, key=counts.get)] += 1
    assert len(extra) == 4


def test_mixed_option_counts_are_balanced_per_count():
    deck = [_plain(i, options=4) for i in range(12)] + [_plain(100 + i, options=2) for i in range(6)]
    questions, _ = arrange_deck(deck, random.Random(1))
    four = Counter(_letters(questions[:12]))
    two = Counter(_letters(questions[12:]))
    assert sorted(four.values()) == [3, 3, 3, 3]
    assert sorted(two.values()) == [3, 3]


def test_no_visible_pattern_is_detected():
    assert aq._looks_patterned([0, 1, 2, 3, 0, 1], [4] * 6)
    assert aq._looks_patterned([3, 2, 1, 0, 3, 2], [4] * 6)
    assert aq._looks_patterned([0, 1, 0, 1, 0, 1], [4] * 6)
    assert not aq._looks_patterned([0, 2, 1, 3, 3, 0], [4] * 6)


def test_assign_positions_keeps_fixed_positions():
    fixed = [None, 3, None, None, 0, None, None, None]
    positions = assign_positions([4] * 8, fixed, random.Random(0))
    assert positions[1] == 3 and positions[4] == 0


def test_correct_answer_text_unchanged_and_options_same_set():
    deck = [_plain(i) for i in range(30)]
    questions, _ = arrange_deck(deck, random.Random(5))
    for before, after in zip(deck, questions):
        assert after["correct_answer"] == before["correct_answer"]
        assert after["options"].count(after["correct_answer"]) == 1
        assert sorted(after["options"]) == sorted(before["options"])
        assert after["question_text"] == before["question_text"]


def test_same_seed_same_result_and_distractors_are_shuffled():
    deck = [_plain(i) for i in range(20)]
    one, _ = arrange_deck(deck, random.Random(42))
    two, _ = arrange_deck(deck, random.Random(42))
    assert one == two
    assert arrange_deck(deck, random.Random(43))[0] != one
    distractor_orders = {tuple(o for o in q["options"] if o != q["correct_answer"])[0][:5] for q in one}
    assert len(distractor_orders) > 1  # not always the model's distractor order


def test_request_rng_uses_injected_seed(monkeypatch):
    monkeypatch.setattr(aq, "SEED", 9)
    assert aq.request_rng().random() == random.Random(9).random()


# --- A2. exceptions ---------------------------------------------------------

@pytest.mark.parametrize("option", [
    "All of the above", "None of the above", "all of these", "Both A and B", "Neither A nor B",
    "A and C only", "A, B and C", "Both (a) and (c)",
])
def test_options_referring_to_other_options_are_detected(option):
    assert refers_to_other_options(_q("Mitochondria", ["Ribosomes", "Golgi body", option]))


def test_ordinary_options_are_not_exceptions():
    assert not refers_to_other_options(_q("Both lungs and heart", ["A kidney", "Only the brain", "Liver"]))


def test_all_of_the_above_keeps_original_order():
    question = _q("All of the above", ["Light", "Water", "Carbon dioxide"])
    deck = [question] + [_plain(i) for i in range(8)]
    arranged, exceptions = arrange_deck(deck, random.Random(0))
    assert arranged[0]["options"] == ["All of the above", "Light", "Water", "Carbon dioxide"]
    assert exceptions == {"kept_order": 1, "sorted": 0}


@pytest.mark.parametrize("options, expected", [
    (["16", "2", "8", "4"], ["2", "4", "8", "16"]),
    (["1945", "1918", "1939", "1989"], ["1918", "1939", "1945", "1989"]),
    (["10 kg", "2.5 kg", "100 kg", "-3 kg"], ["-3 kg", "2.5 kg", "10 kg", "100 kg"]),
    (["$1,200", "$300", "$45", "$5,000"], ["$45", "$300", "$1,200", "$5,000"]),
    (["20-30 \u00b0C", "0-10 \u00b0C", "10-20 \u00b0C", "30-40 \u00b0C"],
     ["0-10 \u00b0C", "10-20 \u00b0C", "20-30 \u00b0C", "30-40 \u00b0C"]),
    (["75%", "25%", "50%", "100%"], ["25%", "50%", "75%", "100%"]),
])
def test_numeric_options_are_sorted(options, expected):
    assert sorted_numeric_options(_q(options[0], options[1:])) == expected


@pytest.mark.parametrize("options", [
    ["500 g", "1 kg", "2 kg", "250 g"],           # mixed units
    ["2 apples", "Four", "8", "16"],               # not all numbers
    ["Version 2", "Version 4", "Version 8", "Version 1"],
])
def test_non_numeric_options_are_not_sorted(options):
    assert sorted_numeric_options(_q(options[0], options[1:])) is None


def test_numeric_question_is_sorted_and_not_counted_in_balance():
    numeric = _q("8", ["2", "16", "4"], text="How many bits are in a byte?")
    deck = [_plain(i) for i in range(20)] + [numeric]
    arranged, exceptions = arrange_deck(deck, random.Random(2))
    assert arranged[-1]["options"] == ["2", "4", "8", "16"] and arranged[-1]["correct_answer"] == "8"
    assert exceptions == {"kept_order": 0, "sorted": 1}
    assert sorted(Counter(_letters(arranged[:20])).values()) == [5, 5, 5, 5]


# --- B2. post-check ---------------------------------------------------------

D40 = "d" * 40


@pytest.mark.parametrize("correct_len, flagged", [(52, False), (53, True)])
def test_longest_ratio_boundary(correct_len, flagged):
    # longest distractor 40: needs > 52 (30%) and > 52 (12 chars).
    question = _q("c" * correct_len, [D40, "e" * 30, "f" * 20])
    assert (length_flag(question) == "correct-longest") is flagged


@pytest.mark.parametrize("correct_len, flagged", [(22, False), (23, True)])
def test_longest_char_boundary(correct_len, flagged):
    # longest distractor 10: 30% is easy, so the 12-character rule decides.
    question = _q("c" * correct_len, ["d" * 10, "e" * 8, "f" * 9])
    assert (length_flag(question) == "correct-longest") is flagged


@pytest.mark.parametrize("correct_len, flagged", [(10, True), (11, False)])
def test_shortest_boundary(correct_len, flagged):
    # shortest distractor 23: correct must be under 23/1.3 and more than 12 shorter.
    question = _q("c" * correct_len, ["d" * 23, "e" * 30, "f" * 40])
    assert (length_flag(question) == "correct-shortest") is flagged


def test_whitespace_is_trimmed_for_lengths():
    assert length_flag(_q("  " + "c" * 20 + "   ", ["d" * 10, "e" * 10, "f" * 10])) is None


def test_stem_keyword_only_in_correct_answer_is_flagged():
    question = _q("Glucose stored in chloroplasts", ["Oxygen released by roots", "Nitrogen from soil", "Water vapour"],
                  text="What does photosynthesis produce in chloroplasts?")
    assert stem_keyword_giveaway(question) == {"chloroplast"}
    assert question_flags(question) == ["stem-keyword"]


def test_stem_keyword_shared_by_a_distractor_is_not_flagged():
    question = _q("Glucose stored in chloroplasts", ["Oxygen made by chloroplasts", "Nitrogen", "Water"],
                  text="What does photosynthesis produce in chloroplasts?")
    assert question_flags(question) == []


def test_stopwords_and_short_words_do_not_count():
    question = _q("Which one is the best answer", ["A red", "A blue", "A green"],
                  text="Which statement is the best answer here?")
    assert stem_keyword_giveaway(question) == set()


@pytest.mark.parametrize("deck_size, budget", [(1, 0), (5, 0), (6, 1), (10, 1), (20, 3), (21, 4), (50, 9)])
def test_flagged_budget_stays_under_20_percent(deck_size, budget):
    assert flagged_budget(deck_size) == budget


# --- B3/B4 and C. through the endpoint --------------------------------------

SECTION = "section{n} " + " ".join(f"word{i}" for i in range(400))  # capacity 8

LONG = "Priority scheduling with aging prevents starvation of long-running tasks (case {k})"
SHORT = ["Round robin (case {k})", "First come first served (case {k})", "Shortest job first (case {k})"]
FIXED_CORRECT = "Priority scheduling with aging (case {k})"
FIXED_DISTRACTORS = ["Round robin with a time quantum (case {k})", "First come first served (case {k})",
                     "Shortest job first by burst (case {k})"]


def _biased(n, k, call=None):
    """Correct answer first and much longer than the distractors."""
    k = f"{n}.{k}"
    return _q(LONG.format(k=k), [d.format(k=k) for d in SHORT], text=f"What is fact {k} about subject {n}?")


def _clean(n, k, call=None):
    k = f"{n}.{k}"
    return _q(FIXED_CORRECT.format(k=k), [d.format(k=k) for d in FIXED_DISTRACTORS],
              text=f"What is fact {k} about subject {n}?")


def _response(payload):
    block = MagicMock()
    block.type, block.text = "text", json.dumps(payload)
    response = MagicMock()
    response.stop_reason, response.content = "end_turn", [block]
    return response


def _fix(item):
    k = re.search(r"\(case ([\d.]+)\)", item["correct_answer"]).group(1)
    return {"id": item["id"], "correct_answer": FIXED_CORRECT.format(k=k),
            "distractors": [d.format(k=k) for d in FIXED_DISTRACTORS]}


class FakeModel:
    """Generation calls answer with make(n, k, call) for K questions; the repair call with repair(items)."""

    def __init__(self, make=_biased, repair=lambda items: [_fix(i) for i in items]):
        self.make, self.repair = make, repair
        self.generation_calls = self.repair_calls = 0
        self.repair_items: list[dict] = []
        self.lock = threading.Lock()
        self.served = Counter()

    def __call__(self, **kwargs):
        content = kwargs["messages"][0]["content"]
        if kwargs["system"] == REPAIR_SYSTEM_PROMPT:
            with self.lock:
                self.repair_calls += 1
            items = json.loads(content.split("\n", 1)[1])
            self.repair_items.extend(items)
            out = self.repair(items)
            if isinstance(out, BaseException):
                raise out
            return _response({"questions": out})
        n = int(re.match(r"section(\d+)", content).group(1))
        count = int(re.search(r"Write at most (\d+)", content).group(1))
        with self.lock:
            self.generation_calls += 1
            call = self.generation_calls
            start = self.served[n]
            self.served[n] += count
        return _response({"questions": [self.make(n, start + j + 1, call) for j in range(count)], "reason": ""})


@pytest.fixture
def seeded(monkeypatch):
    monkeypatch.setattr(aq, "SEED", 1234)


def _stats_line(caplog):
    return next(r.getMessage() for r in caplog.records if r.getMessage().startswith("Answer balance:"))


def test_biased_deck_ends_balanced_and_less_longest_after_repair(api, seeded, caplog):
    model = FakeModel()
    api.messages.create.side_effect = model
    with caplog.at_level(logging.INFO):
        body = _post([SECTION.format(n=n) for n in (1, 2, 3)], target_count=20).json()

    questions = body["questions"]
    assert len(questions) == 20
    assert model.repair_calls == 1 and len(model.repair_items) == 20  # one batched call
    counts = Counter(_letters(questions))
    assert max(counts.values()) - min(counts.values()) <= 1 and _max_run(_letters(questions)) <= 3
    for q in questions:
        assert q["correct_answer"].startswith("Priority scheduling with aging (case ")
        assert q["options"].count(q["correct_answer"]) == 1
    longest_after = sum(aq.is_correct_longest(q) for q in questions)
    assert longest_after <= 6  # at or below 30%

    line = _stats_line(caplog)
    assert "correct positions {A: 5, B: 5, C: 5, D: 5}" in line
    assert "correct-longest 100% (20/20) as generated" in line
    assert "flagged 20, repaired 20, dropped 0" in line
    assert "fact" not in line and "Priority" not in line  # no question text


def test_no_flags_means_no_repair_call(api, seeded):
    model = FakeModel(make=_clean)
    api.messages.create.side_effect = model
    body = _post([SECTION.format(n=1)], target_count=5).json()
    assert len(body["questions"]) == 5 and model.repair_calls == 0


@pytest.mark.parametrize("error", [
    anthropic.APITimeoutError(request=REQUEST),
    anthropic.AuthenticationError(
        "invalid x-api-key",
        response=httpx2.Response(401, request=REQUEST, json={"type": "error", "error": {"type": "authentication_error"}}),
        body={"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}},
    ),
], ids=["timeout", "account-level"])
def test_repair_failure_keeps_questions(api, seeded, caplog, error):
    model = FakeModel(repair=lambda items: error)
    api.messages.create.side_effect = model
    with caplog.at_level(logging.INFO):
        response = _post([SECTION.format(n=1)], target_count=5)
    assert response.status_code == 200
    questions = response.json()["questions"]
    assert len(questions) == 5
    assert all(q["correct_answer"].startswith("Priority scheduling with aging prevents") for q in questions)
    assert any(r.levelname == "WARNING" and "Option repair failed" in r.getMessage() for r in caplog.records)
    assert "flagged 5, repaired 0, dropped 0" in _stats_line(caplog)


def test_repair_that_changes_the_answer_is_rejected(api, seeded):
    def swap(items):
        return [{"id": i["id"], "correct_answer": "Round robin", "distractors": ["Lottery", "FIFO queue", "Batch"]}
                for i in items]
    model = FakeModel(repair=swap, make=lambda n, k, call: _biased(n, k) if call == 1 else _clean(n, k))
    api.messages.create.side_effect = model
    body = _post([SECTION.format(n=1)], target_count=5).json()
    assert all("Round robin" != q["correct_answer"] for q in body["questions"])


def test_still_flagged_over_budget_are_dropped_and_topped_up(api, seeded, caplog):
    # target 5: budget 0. The repair returns nothing usable, so all 5 are
    # dropped; the top-up round (second generation call) replaces them.
    model = FakeModel(repair=lambda items: [], make=lambda n, k, call: _biased(n, k) if call == 1 else _clean(n, k))
    api.messages.create.side_effect = model
    with caplog.at_level(logging.INFO):
        body = _post([SECTION.format(n=1)], target_count=5).json()
    assert model.generation_calls == 2 and model.repair_calls == 1
    assert len(body["questions"]) == 5 and body["content_limited"] is False
    assert all(q["correct_answer"].startswith("Priority scheduling with aging (case ") for q in body["questions"])
    assert "flagged 5, repaired 0, dropped 5" in _stats_line(caplog)
    warnings = [r.getMessage() for r in caplog.records if "still a give-away after repair" in r.getMessage()]
    assert len(warnings) == 5


def test_still_flagged_under_budget_are_kept(api, seeded, caplog):
    # target 20: budget 3. Two questions can't be fixed; both are kept.
    def partial(items):
        return [_fix(i) for i in items[2:]]
    api.messages.create.side_effect = FakeModel(repair=partial)
    with caplog.at_level(logging.INFO):
        body = _post([SECTION.format(n=n) for n in (1, 2, 3)], target_count=20).json()
    assert len(body["questions"]) == 20
    assert "flagged 20, repaired 18, dropped 0" in _stats_line(caplog)


def test_flagged_top_up_questions_use_the_remaining_budget(api, seeded, caplog):
    # First pass clean but short (one question per section call); the top-up
    # answers are give-aways and aren't repaired: budget 3 of 20 keeps 3.
    def make(n, k, call):
        return _clean(n, k) if call <= 3 else _biased(n, k)

    class Short(FakeModel):
        def __call__(self, **kwargs):
            content = kwargs["messages"][0]["content"]
            if "Write at most" in content and "NEW" not in content:
                content = re.sub(r"Write at most \d+", "Write at most 4", content)
                kwargs = {**kwargs, "messages": [{"role": "user", "content": content}]}
            return super().__call__(**kwargs)

    model = Short(make=make)
    api.messages.create.side_effect = model
    with caplog.at_level(logging.INFO):
        body = _post([SECTION.format(n=n) for n in (1, 2, 3)], target_count=20).json()
    assert model.repair_calls == 0
    assert len(body["questions"]) == 12 + 3
    assert "flagged 8, repaired 0, dropped 5" in _stats_line(caplog)
