"""Mocked tests for POST /generate-questions. No real API calls are made."""
import json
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
    api.messages.create.side_effect = (
        [_overloaded_error()] * (1 + qg.MAX_TRANSIENT_RETRIES) + [_ok_response()]
    )

    response = _post([LONG_TEXT, LONG_TEXT])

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
    assert api.messages.create.call_count == 1


def test_model_not_found_returns_503_without_retrying(api, caplog):
    body = {"type": "error", "error": {"type": "not_found_error", "message": "model: claude-nope"}}
    api.messages.create.side_effect = anthropic.NotFoundError(
        "model: claude-nope", response=httpx2.Response(404, request=REQUEST, json=body), body=body
    )

    with caplog.at_level("ERROR", logger="main"):
        response = _post([LONG_TEXT, LONG_TEXT])

    assert response.status_code == 503
    assert response.json() == AI_UNAVAILABLE
    assert api.messages.create.call_count == 1  # no retry, no second slide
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
    api.messages.create.side_effect = (
        [_connection_error()] * (1 + qg.MAX_TRANSIENT_RETRIES) + [_ok_response(questions=[])]
    )

    response = _post([LONG_TEXT, LONG_TEXT])

    assert response.status_code == 200
    assert response.json()["total_questions_generated"] == 0
