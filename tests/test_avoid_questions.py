"""Mocked tests for avoid_questions (regenerating different questions). No real API calls."""
import re

import pytest

from test_target_count import Model, _fact, _post, _question, _questions_response, _text, api  # noqa: F401
from utils import question_allocation as qa
from utils.question_generator import AVOID_INSTRUCTION


def _prompts(api_mock):
    return [call.kwargs["messages"][0]["content"] for call in api_mock.messages.create.call_args_list]


def _prompt_for(api_mock, n):
    return next(p for p in _prompts(api_mock) if p.startswith(f"section{n} "))


def test_avoid_questions_appear_in_the_prompt_with_the_instruction(api):
    api.messages.create.side_effect = Model()
    avoid = ["What is the time quantum in Round Robin?", "Which algorithm minimises average waiting time?"]

    response = _post([_text(1, 200)], target_count=4, avoid_questions=avoid)

    assert response.status_code == 200
    prompt = _prompt_for(api, 1)
    assert "Existing questions:\n- What is the time quantum in Round Robin?\n- Which algorithm minimises average waiting time?\n" in prompt
    assert AVOID_INSTRUCTION in prompt
    assert AVOID_INSTRUCTION == (
        "These questions already exist. Write NEW questions that test different facts or ideas, "
        "or test the same ideas from a different angle. Do not repeat or rephrase them."
    )
    assert "Write at most 4 NEW questions." in prompt


def test_tagged_avoid_questions_go_only_to_their_section(api):
    api.messages.create.side_effect = Model()
    avoid = [
        {"question_text": "Slide one question about paging?", "slide_number": 1},
        {"question_text": "Slide two question about deadlock?", "slide_number": 2},
        "Untagged question about scheduling?",
    ]

    _post([_text(1, 200), _text(2, 200), _text(3, 200)], target_count=6, avoid_questions=avoid)

    p1, p2, p3 = (_prompt_for(api, n) for n in (1, 2, 3))
    assert "Slide one question" in p1 and "Slide two question" not in p1
    assert "Slide two question" in p2 and "Slide one question" not in p2
    assert "Slide one question" not in p3 and "Slide two question" not in p3
    assert all("Untagged question about scheduling?" in p for p in (p1, p2, p3))


def test_untagged_avoid_list_is_truncated_to_the_most_relevant(api):
    api.messages.create.side_effect = Model()
    relevant = [f"How does thrashing relate to paging case {i}?" for i in range(5)]
    unrelated = [f"Unrelated filler item {i}?" for i in range(60)]
    section = "section1 Paging and thrashing: " + "paging thrashing memory frames " * 20

    _post([section], target_count=2, avoid_questions=unrelated[:30] + relevant + unrelated[30:])

    prompt = _prompt_for(api, 1)
    listed = re.findall(r"^- (.+)$", prompt, flags=re.MULTILINE)
    assert len(listed) == qa.MAX_AVOID_IN_PROMPT == 30
    assert all(question in listed for question in relevant)


def test_generated_duplicate_of_an_avoid_question_is_dropped_and_replaced(api, caplog):
    # First pass: the model repeats the deck question (one word changed, a
    # different answer) plus one new question. The repeat is dropped; the
    # top-up round fills the gap.
    deck_question = "Which scheduling algorithm gives each process a fixed time quantum in turn?"
    repeat = "Which scheduling algorithm gives every process a fixed time quantum in turn?"
    new_first = "What happens to Round Robin when the time quantum is very large?"
    new_topup = "Why can Shortest Job First starve long processes?"
    assert qa.token_similarity(deck_question, repeat) > 0.8

    def side_effect(**kw):
        if "NEW questions." in kw["messages"][0]["content"] and api.messages.create.call_count == 1:
            return _questions_response([_question(repeat, "Round Robin (RR)"), _question(new_first, "It behaves like FCFS")])
        return _questions_response([_question(new_topup, "Long jobs keep being passed over")])

    api.messages.create.side_effect = side_effect

    with caplog.at_level("INFO", logger="main"):
        response = _post([_text(1, 300)], target_count=2, avoid_questions=[deck_question])

    body = response.json()
    assert [q["question_text"] for q in body["questions"]] == [new_first, new_topup]
    assert body["content_limited"] is False
    assert api.messages.create.call_count == 2     # first pass + top-up
    assert any(
        f"dropped question repeating one already in the deck: {repeat}" in r.getMessage() for r in caplog.records
    )
    # The top-up prompt lists both the kept question and the deck question.
    topup = _prompts(api)[1]
    assert f"- {new_first}" in topup and f"- {deck_question}" in topup


def test_near_duplicate_of_avoid_question_is_dropped_regardless_of_answer():
    assert qa.matches_any("What is the time quantum used in Round Robin?", ["What is the time quantum in Round Robin?"])
    assert not qa.matches_any("Why can SJF starve long processes?", ["What is the time quantum in Round Robin?"])


def test_section_whose_answers_were_all_repeats_can_still_be_topped_up(api):
    deck = [_fact(1, 1), _fact(1, 2)]
    calls = {"n": 0}

    def side_effect(**kw):
        calls["n"] += 1
        if calls["n"] == 1:   # first pass: only repeats of the deck
            return _questions_response([_question(q, f"a{i}") for i, q in enumerate(deck)])
        return _questions_response([_question("Why does Round Robin need a time quantum?", "fairness")])

    api.messages.create.side_effect = side_effect
    body = _post([_text(1, 300)], target_count=1, avoid_questions=deck).json()

    assert [q["question_text"] for q in body["questions"]] == ["Why does Round Robin need a time quantum?"]


def test_behaviour_unchanged_without_avoid_questions(api):
    for extra in ({}, {"avoid_questions": None}, {"avoid_questions": []}):
        api.messages.create.reset_mock()
        api.messages.create.side_effect = Model()
        body = _post([_text(1, 400), _text(2, 200), _text(3, 100)], target_count=10, **extra).json()

        assert body["total_questions_generated"] == 10
        prompts = _prompts(api)
        assert len(prompts) == 3
        assert all("Existing questions" not in p and "NEW" not in p for p in prompts)
        assert all(re.search(r"Write at most \d+ questions?\.\]$", p) for p in prompts)


def test_content_limited_keeps_the_same_response_fields(api):
    api.messages.create.side_effect = Model()
    body = _post([_text(1, 60)], target_count=10, avoid_questions=["Something else entirely?"]).json()
    assert set(body) == {"filename", "total_questions_generated", "questions", "requested_count", "content_limited"}
    assert body["content_limited"] is True and body["requested_count"] == 10


def test_avoid_questions_validation(api):
    api.messages.create.side_effect = Model()
    ok_mixed = ["plain?", {"question_text": "tagged?", "slide_number": 1}, {"question_text": "no slide?"}]
    assert _post([_text(1, 200)], target_count=1, avoid_questions=ok_mixed).status_code == 200
    assert _post([_text(1, 200)], target_count=1, avoid_questions=["q?"] * 200).status_code == 200

    for bad in (["q?"] * 201, [{"slide_number": 1}], [42], "not a list"):
        assert _post([_text(1, 200)], target_count=1, avoid_questions=bad).status_code == 422
