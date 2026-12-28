"""Mocked tests for target_count: allocation, top-up round, limits. No real API calls."""
import json
import re
import threading
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from auth_helpers import auth_headers

import main
from utils import question_generator as qg
from utils.question_allocation import (
    distribute,
    is_near_duplicate,
    section_capacity,
    token_similarity,
)


# --- allocation (pure) ---------------------------------------------------

@pytest.mark.parametrize("words, capacity", [
    (15, 1), (49, 1), (50, 1), (99, 1), (100, 2), (171, 3), (399, 7), (400, 8), (5000, 8),
])
def test_section_capacity(words, capacity):
    assert section_capacity(words) == capacity


def test_allocation_is_proportional_and_respects_capacity():
    words = [600, 300, 150, 100, 60]
    caps = [section_capacity(w) for w in words]          # [8, 6, 3, 2, 1]
    assert caps == [8, 6, 3, 2, 1]

    for target in range(1, 25):
        allocation = distribute(target, words, caps)
        assert sum(allocation) == min(target, sum(caps))
        assert all(a <= c for a, c in zip(allocation, caps))
        # Longer sections never get fewer questions than shorter ones.
        assert allocation == sorted(allocation, reverse=True)

    # 8: shares 3.97/1.98/0.99/0.66/0.40 -> short ones raised to 1, rest re-spread.
    assert distribute(8, words, caps) == [3, 2, 1, 1, 1]
    # 16: the 600-word section is pinned at its cap of 8, the rest proportional.
    assert distribute(16, words, caps) == [8, 4, 2, 1, 1]
    # More than the content can hold: everyone at capacity.
    assert distribute(50, words, caps) == caps


def test_remainder_goes_to_largest_fractional_parts():
    # 10 over 400/200/100 words (caps 8/4/2): shares 5.71/2.86/1.43 -> floors 5/2/1,
    # 2 left over -> the .86 and the .71.
    assert distribute(10, [400, 200, 100], [8, 4, 2]) == [6, 3, 1]


def test_target_below_number_of_sections_goes_to_longest_first():
    words = [100, 900, 300, 300, 50]
    caps = [section_capacity(w) for w in words]
    assert distribute(3, words, caps) == [0, 1, 1, 1, 0]
    assert distribute(1, words, caps) == [0, 1, 0, 0, 0]


def test_sections_with_no_capacity_get_nothing():
    assert distribute(5, [500, 10, 500], [8, 0, 8]) == [3, 0, 2]


def test_near_duplicate_needs_same_answer_and_similar_text():
    base = {"question_text": "Which algorithm picks the process with the shortest next CPU burst?",
            "correct_answer": "SJF"}
    rephrased = {"question_text": "Which algorithm picks the process with the shortest next CPU burst first?",
                 "correct_answer": "sjf"}
    same_text_other_answer = {**rephrased, "correct_answer": "SRTF"}
    different = {"question_text": "What problem can SJF cause for long processes?", "correct_answer": "SJF"}

    assert token_similarity(base["question_text"], rephrased["question_text"]) > 0.8
    assert is_near_duplicate(rephrased, [base])
    assert not is_near_duplicate(same_text_other_answer, [base])
    assert not is_near_duplicate(different, [base])


# --- endpoint with a mock model that obeys "Write at most K" ------------------

def _text(n, words):
    return f"section{n} " + "word " * (words - 1)


def _questions_response(questions):
    block = MagicMock()
    block.type = "text"
    block.text = json.dumps({"questions": questions, "reason": ""})
    response = MagicMock()
    response.stop_reason = "end_turn"
    response.content = [block]
    return response


def _question(text, answer):
    # Distractors as long as the answer, so no length give-away is flagged.
    options = [answer, *(f"{answer} {letter}" for letter in "bcd")]
    return {"question_text": text, "options": options, "correct_answer": answer,
            "difficulty": "easy", "topic_tag": "t"}


def _fact(n, k):
    return f"What does fact number {k} of topic {n} say about scheduling behaviour?"


class Model:
    """Mock Claude: answers each request with up to K questions ("Write at most K").

    `limit` caps how many a section can ever produce in total (the content runs
    out); `topup_extra` adds questions to top-up answers (duplicates, overshoot).
    """

    def __init__(self, limit=None, first_pass_limit=None, topup_extra=None):
        self.limit = limit or {}
        self.first_pass_limit = first_pass_limit or {}
        self.topup_extra = topup_extra or {}
        self.produced: dict[int, int] = {}
        self.requests: list[str] = []
        self.lock = threading.Lock()

    def __call__(self, **kwargs):
        content = kwargs["messages"][0]["content"]
        n = int(re.match(r"section(\d+)", content).group(1))
        k = int(re.search(r"Write at most (\d+)", content).group(1))
        topup = "NEW" in content
        with self.lock:
            self.requests.append(content)
            done = self.produced.get(n, 0)
            room = self.limit.get(n, 99) - done
            if not topup:
                room = min(room, self.first_pass_limit.get(n, 99))
            count = max(0, min(k, room))
            self.produced[n] = done + count
        questions = [_question(_fact(n, done + j + 1), f"s{n}-answer-{done + j + 1}") for j in range(count)]
        if topup:
            questions = self.topup_extra.get(n, []) + questions
        return _questions_response(questions)


@pytest.fixture
def api(monkeypatch):
    client = MagicMock()
    monkeypatch.setattr(main, "get_ai_client", lambda: client)
    monkeypatch.setattr(qg.time, "sleep", lambda _seconds: None)
    return client


def _post(texts, **extra):
    payload = {
        "filename": "lecture.pdf",
        "file_type": "pdf",
        "slide_count": len(texts),
        "slides": [{"slide_number": i, "text": t} for i, t in enumerate(texts, start=1)],
        **extra,
    }
    return TestClient(main.app).post("/generate-questions", json=payload, headers=auth_headers())


def _per_slide(body):
    counts: dict[int, int] = {}
    for q in body["questions"]:
        counts[q["slide_number"]] = counts.get(q["slide_number"], 0) + 1
    return counts


def test_target_is_met_when_content_allows(api):
    model = Model()
    api.messages.create.side_effect = model

    response = _post([_text(1, 400), _text(2, 200), _text(3, 100), "Thank you"], target_count=10)

    body = response.json()
    assert response.status_code == 200
    assert body["total_questions_generated"] == 10
    assert body["requested_count"] == 10
    assert body["content_limited"] is False
    assert _per_slide(body) == {1: 6, 2: 3, 3: 1}       # proportional allocation
    assert [q["slide_number"] for q in body["questions"]] == [1] * 6 + [2] * 3 + [3]
    assert api.messages.create.call_count == 3          # no top-up needed; short slide never sent
    asks = sorted(int(re.search(r"Write at most (\d+)", r).group(1)) for r in model.requests)
    assert asks == [1, 3, 6]


def test_small_file_returns_fewer_with_content_limited(api, caplog):
    api.messages.create.side_effect = Model()

    with caplog.at_level("INFO", logger="main"):
        response = _post([_text(1, 60), _text(2, 120)], target_count=30)

    body = response.json()
    assert body["total_questions_generated"] == 3        # capacities 1 + 2
    assert body["requested_count"] == 30
    assert body["content_limited"] is True
    assert ("Requested 30, generated 3: content capacity 3 over 2 usable section(s)."
            in [r.getMessage() for r in caplog.records])
    assert api.messages.create.call_count == 2           # already at capacity: no top-up


def test_top_up_round_asks_for_new_questions_and_drops_duplicates(api, caplog):
    # Section 1 (300 words, capacity 6) gives only 3 in the first pass.
    # In the top-up it also returns a rephrasing of question 1 (same answer).
    rephrased = _question("What does fact number 1 of topic 1 really say about scheduling behaviour?", "s1-answer-1")
    model = Model(first_pass_limit={1: 3}, topup_extra={1: [rephrased]})
    api.messages.create.side_effect = model

    with caplog.at_level("INFO", logger="main"):
        response = _post([_text(1, 300)], target_count=6)

    body = response.json()
    texts = [q["question_text"] for q in body["questions"]]
    assert api.messages.create.call_count == 2
    topup_request = model.requests[1]
    assert "Write at most 3 NEW questions" in topup_request
    assert "Do not repeat or rephrase them." in topup_request
    for k in (1, 2, 3):
        assert f"- {_fact(1, k)}" in topup_request
    # The top-up answer was [rephrased, fact 4, fact 5, fact 6] -> limited to 3 kept
    # in model order -> rephrased dropped as a near-duplicate -> facts 4 and 5 remain.
    assert texts == [_fact(1, k) for k in (1, 2, 3, 4, 5)]
    assert body["content_limited"] is True
    assert any("dropped top-up question as a near-duplicate" in r.getMessage() for r in caplog.records)


def test_top_up_spreads_the_shortfall_and_reaches_the_target(api):
    # Both sections under-deliver in the first pass; the top-up fills the gap.
    model = Model(first_pass_limit={1: 2, 2: 1})
    api.messages.create.side_effect = model

    response = _post([_text(1, 400), _text(2, 400)], target_count=10)

    body = response.json()
    assert body["total_questions_generated"] == 10
    assert body["content_limited"] is False
    # First pass: 5 + 5 asked, 2 + 1 given. Shortfall 7 split by word count
    # (equal: 3.5 each, tie to the earlier section) -> 4 + 3 more.
    assert _per_slide(body) == {1: 6, 2: 4}
    assert api.messages.create.call_count == 4           # 2 first pass + 2 top-up
    # Section order kept: section 1's first-pass then top-up, then section 2's.
    assert [q["slide_number"] for q in body["questions"]] == [1] * 6 + [2] * 4


def test_target_is_never_exceeded_even_if_the_model_overshoots(api):
    # The model ignores "at most K" and always returns 8 questions.
    api.messages.create.side_effect = lambda **kw: _questions_response(
        [_question(f"{kw['messages'][0]['content'][:9]} q{i}?", f"{kw['messages'][0]['content'][:9]}-{i}")
         for i in range(8)]
    )

    for target in (1, 7, 13, 50):
        body = _post([_text(n, 400) for n in range(1, 8)], target_count=target).json()
        assert body["total_questions_generated"] == min(target, 7 * 8)
        assert len(body["questions"]) <= target


def test_admin_sections_are_not_topped_up(api):
    # Section 2 answers [] (cover page): no top-up call for it.
    def model(**kw):
        content = kw["messages"][0]["content"]
        if content.startswith("section2"):
            return _questions_response([])
        return Model()(**kw)

    api.messages.create.side_effect = model
    response = _post([_text(1, 60), _text(2, 400)], target_count=20)

    assert response.json()["total_questions_generated"] == 1
    assert api.messages.create.call_count == 2


@pytest.mark.parametrize("target_count", [0, -1, 51, 100, "lots", 2.5])
def test_target_count_out_of_range_is_422(api, target_count):
    response = _post([_text(1, 400)], target_count=target_count)
    assert response.status_code == 422
    api.messages.create.assert_not_called()


@pytest.mark.parametrize("target_count", [1, 50])
def test_target_count_bounds_are_accepted(api, target_count):
    api.messages.create.side_effect = Model()
    response = _post([_text(n, 400) for n in range(1, 8)], target_count=target_count)
    assert response.status_code == 200
    assert response.json()["total_questions_generated"] == target_count


def test_target_count_defaults_to_20(api):
    api.messages.create.side_effect = Model()
    body = _post([_text(n, 400) for n in range(1, 4)]).json()
    assert body["requested_count"] == 20
    assert body["total_questions_generated"] == 20
