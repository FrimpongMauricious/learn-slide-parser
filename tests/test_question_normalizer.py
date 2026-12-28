"""correct_answer/option normalisation. Mocked: no real API calls."""
import json
import logging
from unittest.mock import MagicMock

import pytest

from test_target_count import _post, api  # noqa: F401
from utils.question_normalizer import clean, normalize_question

OPTIONS = ["Paris", "London", "Berlin", "Madrid"]


def _q(answer, options=OPTIONS, text="What is the capital of France?"):
    return {"question_text": text, "options": list(options), "correct_answer": answer,
            "difficulty": "easy", "topic_tag": "geography"}


def _answer(answer, options=OPTIONS):
    question, problem = normalize_question(_q(answer, options))
    assert problem is None, problem
    return question["correct_answer"]


def _problem(answer, options=OPTIONS):
    question, problem = normalize_question(_q(answer, options))
    assert question is None
    return problem


# --- 1. whitespace ---------------------------------------------------------

def test_clean_trims_and_collapses_whitespace():
    assert clean("  New \t  York\n City ") == "New York City"


def test_options_and_answer_are_cleaned():
    question, _ = normalize_question(_q("  Paris  ", ["  Paris ", "Lon   don", "Berlin\n", " Madrid"]))
    assert question["options"] == ["Paris", "Lon don", "Berlin", "Madrid"]
    assert question["correct_answer"] == "Paris"


def test_other_fields_are_kept():
    question, _ = normalize_question(_q("Paris"))
    assert question["question_text"] == "What is the capital of France?"
    assert question["difficulty"] == "easy" and question["topic_tag"] == "geography"


# --- 2. exact match -------------------------------------------------------

def test_exact_match_is_kept():
    assert _answer("Berlin") == "Berlin"


def test_exact_match_wins_over_letter_label():
    # An option that is literally "B" is the answer, not the second option.
    assert _answer("B", ["A", "B", "AB", "O"]) == "B"


# --- 3a. case-insensitive -------------------------------------------------

def test_case_insensitive_match():
    assert _answer("PARIS") == "Paris"
    assert _answer("  madrid ") == "Madrid"


def test_ambiguous_case_insensitive_match_is_not_used():
    # "CO" (carbon monoxide) and "Co" (cobalt) are different options.
    assert _problem("co", ["CO", "Co", "Cu", "C"]) == "correct_answer matches no option"


# --- 3b. bare letter label ------------------------------------------------

@pytest.mark.parametrize("label, expected", [
    ("A", "Paris"), ("b", "London"), ("B)", "London"), ("(c)", "Berlin"), ("C.", "Berlin"),
    ("D:", "Madrid"), ("Option C", "Berlin"), ("option d", "Madrid"), ("Option (B)", "London"),
])
def test_letter_label_maps_by_position(label, expected):
    assert _answer(label) == expected


def test_letter_beyond_option_count_is_dropped():
    assert _problem("D", ["True", "False", "Unknown"]) == "correct_answer matches no option"


def test_letters_e_and_f_work_with_six_options():
    six = ["one", "two", "three", "four", "five", "six"]
    assert _answer("E", six) == "five"
    assert _answer("(f)", six) == "six"


# --- 3c. letter label + option text --------------------------------------

@pytest.mark.parametrize("answer", ["B. London", "B) London", "(b) london", "B: London", "B - London",
                                    "Option B: London", "b.  London "])
def test_label_followed_by_option_text(answer):
    assert _answer(answer) == "London"


def test_label_and_text_that_disagree_are_dropped():
    # "B" is London but the text says Paris: ambiguous, so not guessed.
    assert _problem("B. Paris") == "correct_answer matches no option"


def test_label_with_unknown_text_is_dropped():
    assert _problem("B. Rome") == "correct_answer matches no option"


def test_word_starting_with_a_letter_is_not_a_label():
    assert _problem("Brussels") == "correct_answer matches no option"


def test_option_that_looks_labelled_still_matches_exactly():
    options = ["C. elegans", "E. coli", "S. aureus", "B. subtilis"]
    assert _answer("E. coli", options) == "E. coli"
    assert _answer("e. COLI", options) == "E. coli"


# --- 4. no match ----------------------------------------------------------

@pytest.mark.parametrize("answer", ["Rome", "", "   ", "E", "Option Z"])
def test_no_match_is_dropped(answer):
    assert _problem(answer) == "correct_answer matches no option"


# --- 5. unusable options --------------------------------------------------

def test_duplicate_options_after_cleaning_are_dropped():
    assert _problem("Paris", ["Paris", " Paris ", "Berlin", "Madrid"]) == "duplicate options"
    assert _problem("New York", ["New York", "New  York", "Boston", "Chicago"]) == "duplicate options"


def test_options_differing_only_in_case_are_not_duplicates():
    assert _answer("CO", ["CO", "Co", "Cu", "C"]) == "CO"


@pytest.mark.parametrize("count, ok", [(0, False), (1, False), (2, True), (4, True), (6, True), (7, False)])
def test_option_count_limits(count, ok):
    options = [f"option {i}" for i in range(count)]
    question, problem = normalize_question(_q("option 0", options))
    if ok:
        assert question is not None
    else:
        assert question is None and problem == f"{count} options (need 2-6)"


def test_empty_option_is_dropped():
    assert _problem("Paris", ["Paris", "  ", "Berlin", "Madrid"]) == "an empty option"


# --- in the endpoint ------------------------------------------------------

SECTION_TEXT = "section1 " + " ".join(f"word{i}" for i in range(120))  # capacity 2


def _response(questions):
    block = MagicMock()
    block.type, block.text = "text", json.dumps({"questions": questions, "reason": ""})
    response = MagicMock()
    response.stop_reason, response.content = "end_turn", [block]
    return response


GOOD = _q("b) London", text="Which city is the capital of the United Kingdom?")
BAD = _q("Rome", text="Which city hosts the Colosseum and the Vatican museums nearby?")
REPLACEMENT = _q("Berlin", text="Which city was divided by a wall between 1961 and 1989?")


def test_bad_question_dropped_with_short_warning_and_others_kept(api, caplog):
    api.messages.create.return_value = _response([GOOD, BAD])
    with caplog.at_level(logging.WARNING):
        body = _post([SECTION_TEXT], target_count=1).json()
    assert [q["question_text"] for q in body["questions"]] == [GOOD["question_text"]]
    assert body["questions"][0]["correct_answer"] == "London"
    warning = next(r.getMessage() for r in caplog.records if "dropped question" in r.getMessage())
    assert warning.startswith("Slide 1: ") and "correct_answer matches no option" in warning
    assert "'Which city hosts the Colosseum and the" in warning and "...'" in warning
    assert BAD["question_text"] not in warning and "Rome" not in warning


def test_top_up_replaces_a_dropped_question(api):
    def model(**kwargs):
        topup = "NEW" in kwargs["messages"][0]["content"]
        return _response([REPLACEMENT] if topup else [GOOD, BAD])
    api.messages.create.side_effect = model
    body = _post([SECTION_TEXT], target_count=2).json()
    assert [q["question_text"] for q in body["questions"]] == [GOOD["question_text"], REPLACEMENT["question_text"]]
    assert body["content_limited"] is False
    assert api.messages.create.call_count == 2


def test_section_whose_only_questions_were_bad_still_gets_a_top_up(api):
    # No accepted questions to show, so the top-up prompt is a plain re-ask:
    # tell the calls apart by order.
    api.messages.create.side_effect = [_response([BAD]), _response([REPLACEMENT])]
    body = _post([SECTION_TEXT], target_count=1).json()
    assert [q["correct_answer"] for q in body["questions"]] == ["Berlin"]
    assert api.messages.create.call_count == 2


def test_without_the_drop_an_empty_answer_gets_no_top_up(api):
    # The model saying "nothing to quiz on" is respected: no second call.
    api.messages.create.return_value = _response([])
    assert _post([SECTION_TEXT], target_count=1).json()["questions"] == []
    assert api.messages.create.call_count == 1


def test_returned_options_are_clean_and_contain_the_answer(api):
    messy = _q(" (C) ", ["  Paris", "London  ", " Berlin ", "Madrid"])
    api.messages.create.return_value = _response([messy])
    question = _post([SECTION_TEXT], target_count=1).json()["questions"][0]
    assert sorted(question["options"]) == sorted(OPTIONS)
    assert question["correct_answer"] == "Berlin" and question["correct_answer"] in question["options"]


def test_structurally_malformed_response_still_drops_the_section(api):
    broken = {**GOOD, "options": "Paris, London"}  # not a list
    api.messages.create.return_value = _response([GOOD, broken])
    body = _post([SECTION_TEXT], target_count=2).json()
    assert body["questions"] == [] and body["content_limited"] is True
