"""Mocked tests for POST /generate-questions. No real API calls are made.

Calls run concurrently, so mocks that must behave differently per section
decide from the request content (see _by_section), never from call order.
"""
import json
import threading
import time
from unittest.mock import MagicMock

import anthropic
import httpx2
import pytest
from fastapi.testclient import TestClient

import main
from utils import question_generator as qg

LONG_TEXT = "word " * 20   # above MIN_WORDS_FOR_QUESTIONS
SHORT_TEXT = "Thank you"   # below it

REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")

AI_UNAVAILABLE = {
    "detail": "AI question generation is temporarily unavailable.",
    "code": "AI_UNAVAILABLE",
}


QUESTION = {
    "question_text": "Q?",
    "options": ["a", "b", "c", "d"],
    "correct_answer": "a",
    "difficulty": "easy",
    "topic_tag": "t",
}


def _ok_response(questions=(QUESTION,)):
    block = MagicMock()
    block.type = "text"
    block.text = json.dumps({"questions": list(questions)})
    response = MagicMock()
    response.stop_reason = "end_turn"
    response.content = [block]
    return response


def _connection_error():
    return anthropic.APIConnectionError(request=REQUEST)


def _overloaded_error():
    body = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    return anthropic.InternalServerError(
        "Overloaded", response=httpx2.Response(529, request=REQUEST, json=body), body=body
    )


def _auth_error():
    body = {"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}}
    return anthropic.AuthenticationError(
        "invalid x-api-key", response=httpx2.Response(401, request=REQUEST, json=body), body=body
    )


@pytest.fixture
def api(monkeypatch):
    """A mocked Claude client wired into the app, with retry sleeps disabled."""
    client = MagicMock()
    monkeypatch.setattr(main, "get_ai_client", lambda: client)
    monkeypatch.setattr(qg.time, "sleep", lambda _seconds: None)
    return client


def _section_text(n, base=LONG_TEXT):
    return f"section{n} {base}"


def _by_section(behaviours, default=None):
    """side_effect that picks a response/exception by the 'sectionN' marker in the request.

    behaviours maps N -> a response, an exception, or a list consumed per call for that section.
    """
    lock = threading.Lock()
    queues = {n: list(b) if isinstance(b, list) else None for n, b in behaviours.items()}

    def side_effect(**kwargs):
        content = kwargs["messages"][0]["content"]
        number = int(content.split()[0].removeprefix("section"))
        behaviour = behaviours.get(number, default)
        with lock:
            if queues.get(number):
                behaviour = queues[number].pop(0)
        if isinstance(behaviour, BaseException):
            raise behaviour
        return behaviour

    return side_effect


# The api fixture disables time.sleep (to skip retry backoff); test delays
# must use the real one.
_real_sleep = time.sleep


class InFlight:
    """Counts concurrent calls; wraps a side_effect with an optional per-call delay."""

    def __init__(self, inner, delay=lambda kwargs: 0.0):
        self.inner, self.delay = inner, delay
        self.current = self.peak = 0
        self.lock = threading.Lock()

    def __call__(self, **kwargs):
        with self.lock:
            self.current += 1
            self.peak = max(self.peak, self.current)
        try:
            _real_sleep(self.delay(kwargs))
            return self.inner(**kwargs)
        finally:
            with self.lock:
                self.current -= 1


def _post(texts):
    payload = {
        "filename": "lecture.pptx",
        "file_type": "pptx",
        "slide_count": len(texts),
        "slides": [{"slide_number": i, "text": t} for i, t in enumerate(texts, start=1)],
    }
    return TestClient(main.app).post("/generate-questions", json=payload)


def test_all_slides_fail_transiently_returns_503(api):
    api.messages.create.side_effect = _connection_error()

    response = _post([LONG_TEXT, LONG_TEXT, SHORT_TEXT])

    assert response.status_code == 503
    assert response.json() == AI_UNAVAILABLE
    # 2 slides sent x (1 attempt + MAX_TRANSIENT_RETRIES retries); short slide never sent.
    assert api.messages.create.call_count == 2 * (1 + qg.MAX_TRANSIENT_RETRIES)


def test_some_slides_fail_some_succeed_returns_200_partial(api):
    # Slide 1: overloaded on every attempt. Slide 2: succeeds first time.
    api.messages.create.side_effect = _by_section({1: _overloaded_error(), 2: _ok_response()})

    response = _post([_section_text(1), _section_text(2)])

    assert response.status_code == 200
    body = response.json()
    assert body["total_questions_generated"] == 1
    assert [q["slide_number"] for q in body["questions"]] == [2]


def test_all_slides_too_short_returns_200_with_zero_questions(api):
    response = _post([SHORT_TEXT, "Title slide", ""])

    assert response.status_code == 200
    assert response.json() == {
        "filename": "lecture.pptx",
        "total_questions_generated": 0,
        "questions": [],
    }
    api.messages.create.assert_not_called()


def test_account_level_error_returns_503_without_retrying(api):
    api.messages.create.side_effect = _auth_error()

    response = _post([LONG_TEXT, LONG_TEXT])

    assert response.status_code == 503
    assert response.json() == AI_UNAVAILABLE
    assert api.messages.create.call_count <= 2  # one attempt per slide at most, no retries


def test_model_not_found_returns_503_without_retrying(api, caplog):
    body = {"type": "error", "error": {"type": "not_found_error", "message": "model: claude-nope"}}
    api.messages.create.side_effect = anthropic.NotFoundError(
        "model: claude-nope", response=httpx2.Response(404, request=REQUEST, json=body), body=body
    )

    with caplog.at_level("ERROR", logger="main"):
        response = _post([LONG_TEXT, LONG_TEXT])

    assert response.status_code == 503
    assert response.json() == AI_UNAVAILABLE
    assert api.messages.create.call_count <= 2  # one attempt per slide at most, no retries
    errors = [r for r in caplog.records if r.levelname == "ERROR"]
    assert errors and "model: claude-nope" in errors[0].getMessage()


def test_options_are_shuffled_and_correct_answer_still_matches(api, monkeypatch):
    # Deterministic "shuffle": reverse, so the correct answer moves from first to last.
    monkeypatch.setattr(qg.random, "shuffle", lambda items: items.reverse())
    api.messages.create.return_value = _ok_response()

    response = _post([LONG_TEXT])

    assert response.status_code == 200
    question = response.json()["questions"][0]
    assert question["options"] == ["d", "c", "b", "a"]
    assert question["correct_answer"] == "a"
    assert question["correct_answer"] in question["options"]


def test_real_shuffle_keeps_the_same_options():
    for _ in range(50):
        shuffled = qg._shuffle_options(QUESTION)
        assert sorted(shuffled["options"]) == sorted(QUESTION["options"])
        assert shuffled["correct_answer"] in shuffled["options"]
    assert QUESTION["options"] == ["a", "b", "c", "d"]  # original not mutated


def test_administrative_slides_with_no_questions_return_200_not_503(api):
    # Model answers {"questions": []} for title / marking-scheme slides.
    api.messages.create.return_value = _ok_response(questions=[])

    response = _post([LONG_TEXT, LONG_TEXT])

    assert response.status_code == 200
    assert response.json()["total_questions_generated"] == 0
    assert api.messages.create.call_count == 2


def test_empty_answer_counts_as_success_against_transient_failures(api):
    # Slide 1 fails transiently every attempt; slide 2 is answered with no questions.
    api.messages.create.side_effect = _by_section({1: _connection_error(), 2: _ok_response(questions=[])})

    response = _post([_section_text(1), _section_text(2)])

    assert response.status_code == 200
    assert response.json()["total_questions_generated"] == 0


def test_empty_result_logs_the_model_reason(api, caplog):
    block = MagicMock()
    block.type = "text"
    block.text = json.dumps({"questions": [], "reason": "Cover page with student names and IDs."})
    empty = MagicMock()
    empty.stop_reason = "end_turn"
    empty.content = [block]
    api.messages.create.return_value = empty

    with caplog.at_level("INFO", logger="utils.question_generator"):
        response = _post([LONG_TEXT])

    assert response.status_code == 200
    assert "reason" not in response.text  # never leaked to API clients
    assert any("Cover page with student names and IDs." in r.getMessage() for r in caplog.records)


# --- caps and document-reference filter ---------------------------------

LONG_SECTION_TEXT = "word " * 200   # exactly LONG_SECTION_WORDS


def _q(n, question_text=None, options=None):
    return {
        **QUESTION,
        "question_text": question_text or f"Q{n}?",
        "options": options or [f"a{n}", f"b{n}", f"c{n}", f"d{n}"],
        "correct_answer": (options or [f"a{n}"])[0],
    }


def _texts(response):
    return [q["question_text"] for q in response.json()["questions"]]


def test_short_section_is_capped_at_3_keeping_model_order(api):
    api.messages.create.return_value = _ok_response([_q(i) for i in range(1, 6)])

    response = _post([LONG_TEXT])  # 20 words

    assert _texts(response) == ["Q1?", "Q2?", "Q3?"]
    assert "Write at most 3 questions." in api.messages.create.call_args.kwargs["messages"][0]["content"]


def test_long_section_is_capped_at_5_keeping_model_order(api):
    api.messages.create.return_value = _ok_response([_q(i) for i in range(1, 8)])

    response = _post([LONG_SECTION_TEXT])  # 200 words

    assert _texts(response) == ["Q1?", "Q2?", "Q3?", "Q4?", "Q5?"]
    assert "Write at most 5 questions." in api.messages.create.call_args.kwargs["messages"][0]["content"]


def test_total_cap_of_40_stops_sending_further_sections(api, caplog):
    api.messages.create.return_value = _ok_response([_q(i) for i in range(1, 4)])  # 3 per section

    with caplog.at_level("INFO", logger="main"):
        response = _post([LONG_TEXT] * 20)

    assert response.status_code == 200
    body = response.json()
    assert body["total_questions_generated"] == main.MAX_QUESTIONS_PER_REQUEST == 40
    assert len(body["questions"]) == 40
    # Batches of 5 sections: 1-5 (15), 6-10 (30), 11-15 (45 -> trimmed to 40).
    # Sections 16-20 are never sent.
    assert api.messages.create.call_count == 15
    assert [q["slide_number"] for q in body["questions"]][-1] == 14
    assert any("Reached the cap of 40 questions" in r.getMessage() for r in caplog.records)


def test_questions_referring_to_the_document_are_dropped_and_logged(api, caplog):
    api.messages.create.return_value = _ok_response([
        _q(1, question_text="What does the slide say about paging?"),
        _q(2, options=["Shown in The Diagram", "b", "c", "d"]),
        _q(3, question_text="Which scheduler is MENTIONED IN the notes?"),
        _q(4, question_text="What does the textbook call a context switch?"),  # "textbook" is fine
    ])

    with caplog.at_level("WARNING", logger="utils.question_generator"):
        response = _post([LONG_TEXT])

    assert _texts(response) == ["What does the textbook call a context switch?"]
    drops = [r.getMessage() for r in caplog.records if "dropped question" in r.getMessage()]
    assert len(drops) == 3


def test_filter_runs_before_the_cap(api):
    api.messages.create.return_value = _ok_response([
        _q(1, question_text="Per the slide, what is RR?"),
        _q(2, question_text="In this section, what is SJF?"),
        _q(3), _q(4), _q(5),
    ])

    response = _post([LONG_TEXT])

    assert _texts(response) == ["Q3?", "Q4?", "Q5?"]


# --- concurrency -----------------------------------------------------------

def _numbered_questions(n):
    return _ok_response([_q(1, question_text=f"S{n}Q1?"), _q(2, question_text=f"S{n}Q2?")])


def test_sections_run_concurrently_but_questions_stay_in_section_order(api):
    behaviours = {n: _numbered_questions(n) for n in range(1, 13)}
    # Earlier sections answer slower, so they finish last within each batch.
    tracker = InFlight(_by_section(behaviours), delay=lambda kw: 0.05 * (13 - int(kw["messages"][0]["content"].split()[0][7:])) / 12)
    api.messages.create.side_effect = tracker

    response = _post([_section_text(n) for n in range(1, 13)] + [SHORT_TEXT])

    assert response.status_code == 200
    assert _texts(response) == [f"S{n}Q{q}?" for n in range(1, 13) for q in (1, 2)]
    assert [q["slide_number"] for q in response.json()["questions"]] == [n for n in range(1, 13) for _ in (1, 2)]
    assert 1 < tracker.peak <= main.MAX_CONCURRENT_AI_CALLS == 5


def test_total_cap_under_concurrency_with_uneven_latency(api):
    # 4 questions per section from a 200+ word section (cap 5), random-ish latency.
    long_text = "word " * 200
    behaviours = {n: _ok_response([_q(i, question_text=f"S{n}Q{i}?") for i in range(1, 5)]) for n in range(1, 21)}
    tracker = InFlight(_by_section(behaviours), delay=lambda kw: (hash(kw["messages"][0]["content"][:9]) % 5) / 100)
    api.messages.create.side_effect = tracker

    response = _post([_section_text(n, long_text) for n in range(1, 21)])

    body = response.json()
    assert body["total_questions_generated"] == 40
    # Batches: 1-5 (20), 6-10 (40) -> cap reached exactly; sections 11-20 never sent.
    assert api.messages.create.call_count == 10
    assert _texts(response) == [f"S{n}Q{i}?" for n in range(1, 11) for i in range(1, 5)]
    assert tracker.peak <= 5


def test_account_level_error_aborts_and_cancels_later_batches(api):
    behaviours = {n: _numbered_questions(n) for n in range(1, 16)}
    behaviours[2] = _auth_error()
    tracker = InFlight(_by_section(behaviours), delay=lambda kw: 0.0 if "section2 " in kw["messages"][0]["content"] else 0.3)
    api.messages.create.side_effect = tracker

    started = time.perf_counter()
    response = _post([_section_text(n) for n in range(1, 16)])
    elapsed = time.perf_counter() - started

    assert response.status_code == 503
    assert response.json() == AI_UNAVAILABLE
    # Only the first batch was ever launched; batches 2 and 3 never started.
    assert api.messages.create.call_count <= 5
    # Returned without waiting for the in-flight 0.3 s calls of the first batch.
    assert elapsed < 0.3


def test_all_transient_503_rule_still_applies_under_concurrency(api):
    api.messages.create.side_effect = InFlight(lambda **kw: (_ for _ in ()).throw(_connection_error()))

    response = _post([_section_text(n) for n in range(1, 8)])

    assert response.status_code == 503
    assert api.messages.create.call_count == 7 * (1 + qg.MAX_TRANSIENT_RETRIES)


def test_summary_line_is_logged(api, caplog):
    api.messages.create.return_value = _ok_response()
    with caplog.at_level("INFO", logger="main"):
        _post([LONG_TEXT, LONG_TEXT, SHORT_TEXT])
    summary = [r.getMessage() for r in caplog.records if r.getMessage().startswith("generate-questions:")]
    assert len(summary) == 1
    assert summary[0].startswith("generate-questions: 3 sections, 3 processed, 2 calls, 2 questions, ")
    assert summary[0].endswith("s total, 200")
