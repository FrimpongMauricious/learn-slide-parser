"""Background jobs: lifecycle, progress, failures, cancel, ownership, limits, expiry.

Mocked: fake model outputs and fake OCR, no real API calls.
"""
import threading
import time
from unittest.mock import MagicMock

import anthropic
import httpx2
import pymupdf as fitz
import pytest
from fastapi.testclient import TestClient

import main
from auth_helpers import auth_headers, make_token, random_user
from test_answer_quality import FakeModel, SECTION, _clean, _response
from test_image_understanding import _png, _vision_response
from test_target_count import api  # noqa: F401
from utils import answer_quality as aq
from utils import auth
from utils import image_understanding as iu
from utils import jobs
from utils import question_generator as qg

REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
WAIT_SECONDS = 10


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture(autouse=True)
def fresh_jobs(monkeypatch):
    """A new job store (with a fake clock) per test, recording every update."""
    clock = FakeClock()
    store = jobs.JobStore(clock=clock)
    store.history = []  # (job_id, status, stage, current, total, questions_so_far) after each change
    original_touch = store._touch

    def touch(job):
        original_touch(job)
        store.history.append((job.id, job.status, job.stage, job.current, job.total, job.questions_so_far,
                              dict(job.detail)))

    store._touch = touch
    store.clock_control = clock
    monkeypatch.setattr(jobs, "store", store)
    threads: list[threading.Thread] = []
    real_run = jobs.run

    def run(job, work, on_exit=None):
        thread = real_run(job, work, on_exit)
        threads.append(thread)
        return thread

    monkeypatch.setattr(jobs, "run", run)
    store.threads = threads
    monkeypatch.setattr(aq, "SEED", 99)
    yield store
    for thread in threads:
        thread.join(WAIT_SECONDS)


@pytest.fixture
def client():
    return TestClient(main.app)


def _generate_payload(sections=3, target=12):
    return {
        "filename": "lecture.pdf", "file_type": "pdf", "slide_count": sections,
        "slides": [{"slide_number": n, "text": SECTION.format(n=n)} for n in range(1, sections + 1)],
        "target_count": target,
    }


def _wait(client, job_id, until=lambda body: body["status"] != "running", headers=None):
    deadline = time.monotonic() + WAIT_SECONDS
    while True:
        body = client.get(f"/jobs/{job_id}", headers=headers or auth_headers()).json()
        if until(body):
            return body
        assert time.monotonic() < deadline, body
        time.sleep(0.01)


def _start_generate(client, payload=None, headers=None):
    response = client.post("/generate-questions/jobs", json=payload or _generate_payload(), headers=headers or auth_headers())
    assert response.status_code == 202, response.json()
    assert set(response.json()) == {"job_id"}
    return response.json()["job_id"]


class Gate:
    """Blocks fake model calls until opened; counts calls that started."""

    def __init__(self, inner):
        self.inner, self.opened, self.calls = inner, threading.Event(), 0
        self.lock = threading.Lock()
        self.first_call = threading.Event()

    def __call__(self, **kwargs):
        with self.lock:
            self.calls += 1
        self.first_call.set()
        assert self.opened.wait(WAIT_SECONDS), "gate never opened"
        return self.inner(**kwargs)


# --- lifecycle --------------------------------------------------------------

def test_generate_job_lifecycle_matches_sync_endpoint(api, client, fresh_jobs):
    api.messages.create.side_effect = FakeModel(make=_clean)
    sync = client.post("/generate-questions", json=_generate_payload(), headers=auth_headers()).json()

    gate = Gate(FakeModel(make=_clean))
    api.messages.create.side_effect = gate
    job_id = _start_generate(client)
    assert gate.first_call.wait(WAIT_SECONDS)
    running = client.get(f"/jobs/{job_id}", headers=auth_headers()).json()
    assert running["status"] == "running" and running["stage"] == "writing"
    assert running["progress"] == {"current": 0, "total": 3}
    assert running["questions_so_far"] == 0
    assert "result" not in running and "error" not in running
    gate.opened.set()

    done = _wait(client, job_id)
    assert done["status"] == "done" and done["stage"] == "finishing"
    assert done["result"] == sync
    assert done["questions_so_far"] == len(sync["questions"]) == 12
    assert done["progress"]["current"] == done["progress"]["total"]
    assert done["started_at"].endswith("Z") and done["updated_at"] >= done["started_at"]


def _pdf(tmp_path, pages=3, image_pages=(2,)):
    pdf = fitz.open()
    for n in range(1, pages + 1):
        page = pdf.new_page()
        page.insert_textbox(fitz.Rect(72, 72, 540, 200), " ".join([f"page{n}word"] * 30))  # 15+ words: not rendered
        if n in image_pages:
            page.insert_image(fitz.Rect(72, 220, 372, 445), stream=_png(seed=n))
    path = tmp_path / "notes.pdf"
    pdf.save(path)
    return path.read_bytes()


@pytest.fixture
def vision(monkeypatch):
    mock = MagicMock()
    mock.messages.create.return_value = _vision_response("Processes move from Ready to Running when dispatched.")
    monkeypatch.setattr(qg, "get_ai_client", lambda: mock)
    monkeypatch.setattr(iu, "ocr_image", MagicMock(return_value=("", 0, 0.8)))  # diagram: goes to vision
    return mock


def test_parse_job_lifecycle_and_stages(client, fresh_jobs, vision, tmp_path):
    data = _pdf(tmp_path, pages=3, image_pages=(2, 3))
    sync = client.post("/parse", files={"file": ("notes.pdf", data, "application/pdf")}, headers=auth_headers()).json()

    response = client.post("/parse/jobs", files={"file": ("notes.pdf", data, "application/pdf")}, headers=auth_headers())
    assert response.status_code == 202
    done = _wait(client, response.json()["job_id"])
    assert done["status"] == "done" and done["result"] == sync
    assert done["questions_so_far"] is None
    assert done["progress"] == {"current": 7, "total": 7}  # 3 pages + 2 images x 2 steps

    stages = [stage for (_id, status, stage, *_rest) in fresh_jobs.history if status == "running"]
    assert list(dict.fromkeys(stages)) == ["reading", "reading_images", "finishing"]


def test_parse_job_without_images_skips_the_image_stage(client, fresh_jobs, vision, tmp_path):
    response = client.post("/parse/jobs", files={"file": ("notes.pdf", _pdf(tmp_path, image_pages=()))},
                           headers=auth_headers())
    done = _wait(client, response.json()["job_id"])
    assert done["status"] == "done" and done["progress"] == {"current": 3, "total": 3}
    assert "reading_images" not in [h[2] for h in fresh_jobs.history]


def test_unsupported_upload_is_rejected_before_a_job_exists(client, fresh_jobs):
    response = client.post("/parse/jobs", files={"file": ("notes.txt", b"hi", "text/plain")}, headers=auth_headers())
    assert response.status_code == 400 and fresh_jobs.history == []


# --- progress -----------------------------------------------------------------

def _assert_monotonic(history, job_id):
    rows = [h for h in history if h[0] == job_id]
    currents = [h[3] for h in rows]
    totals = [h[4] for h in rows]
    assert currents == sorted(currents), currents
    assert totals == sorted(totals), totals
    assert len({t for t in totals if t}) <= 2, totals  # set once, may grow once
    assert all(current <= total for current, total in zip(currents, totals))
    return rows


def test_generate_progress_is_monotonic_and_grows_once_for_top_up(api, client, fresh_jobs):
    # Each section answers only 2 of its 4 in the first pass, so a top-up round runs.
    def make(n, k, call):
        return _clean(n, k)

    class Short(FakeModel):
        def __call__(self, **kwargs):
            content = kwargs["messages"][0]["content"]
            if "NEW" not in content:
                content = content.replace("Write at most 4", "Write at most 2")
                kwargs = {**kwargs, "messages": [{"role": "user", "content": content}]}
            return super().__call__(**kwargs)

    api.messages.create.side_effect = Short(make=make)
    job_id = _start_generate(client)
    done = _wait(client, job_id)
    assert done["status"] == "done" and len(done["result"]["questions"]) == 12

    rows = _assert_monotonic(fresh_jobs.history, job_id)
    totals = [r[4] for r in rows if r[4]]
    assert totals[0] == 3 and totals[-1] == 6  # 3 sections, then 3 top-up calls
    stages = list(dict.fromkeys(r[2] for r in rows))
    assert stages == ["writing", "checking_quality", "topping_up", "finishing"]
    questions = [r[5] for r in rows if r[2] == "writing"]
    assert questions == sorted(questions) and max(questions) == 6


def test_parse_progress_is_monotonic(client, fresh_jobs, vision, tmp_path):
    response = client.post("/parse/jobs", files={"file": ("notes.pdf", _pdf(tmp_path, pages=4, image_pages=(1, 2, 4)))},
                           headers=auth_headers())
    job_id = response.json()["job_id"]
    _wait(client, job_id)
    rows = _assert_monotonic(fresh_jobs.history, job_id)
    assert [r[4] for r in rows if r[4]][0] == 4 and rows[-1][4] == 4 + 2 * 3


def test_progress_hooks_do_nothing_outside_a_job():
    jobs.set_stage("writing")
    jobs.add_total(3)
    jobs.advance()
    jobs.set_questions(4)
    jobs.check_cancelled()


def test_advance_never_passes_total_or_goes_back():
    store = jobs.JobStore()
    job = store.create("u", "generate")
    token = jobs._current.set(job)
    try:
        jobs.add_total(2)
        jobs.advance(5)
        assert (job.current, job.total) == (2, 2)
        jobs.advance(-1)
        jobs.add_total(-3)
        assert (job.current, job.total) == (2, 2)
    finally:
        jobs._current.reset(token)


# --- failures -----------------------------------------------------------------

def _auth_error():
    body = {"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}}
    return anthropic.AuthenticationError("invalid x-api-key", response=httpx2.Response(401, request=REQUEST, json=body),
                                         body=body)


def test_generate_job_failure_surfaces_ai_unavailable(api, client):
    api.messages.create.side_effect = _auth_error()
    done = _wait(client, _start_generate(client))
    assert done["status"] == "failed"
    assert done["error"] == {"code": "AI_UNAVAILABLE", "message": "AI question generation is temporarily unavailable."}
    assert "result" not in done


def test_generate_job_all_transient_failures_is_ai_unavailable(api, client):
    api.messages.create.side_effect = anthropic.APIConnectionError(request=REQUEST)
    done = _wait(client, _start_generate(client))
    assert done["status"] == "failed" and done["error"]["code"] == "AI_UNAVAILABLE"


def test_generate_job_without_api_key_fails_with_config_code(client, monkeypatch):
    monkeypatch.setattr(main, "get_ai_client", MagicMock(side_effect=RuntimeError("ANTHROPIC_API_KEY is not set.")))
    done = _wait(client, _start_generate(client))
    assert done["error"] == {"code": "AI_NOT_CONFIGURED", "message": "ANTHROPIC_API_KEY is not set."}


def test_parse_job_failure_codes(client, monkeypatch, tmp_path):
    response = client.post("/parse/jobs", files={"file": ("bad.pdf", b"not a pdf", "application/pdf")}, headers=auth_headers())
    done = _wait(client, response.json()["job_id"])
    assert done["status"] == "failed" and done["error"]["code"] == "PARSE_FAILED"
    assert done["error"]["message"].startswith("Failed to parse file 'bad.pdf'")

    vision = MagicMock()
    vision.messages.create.side_effect = _auth_error()
    monkeypatch.setattr(qg, "get_ai_client", lambda: vision)
    monkeypatch.setattr(iu, "ocr_image", MagicMock(return_value=("", 0, 0.8)))
    response = client.post("/parse/jobs", files={"file": ("notes.pdf", _pdf(tmp_path))}, headers=auth_headers())
    done = _wait(client, response.json()["job_id"])
    assert done["error"]["code"] == "AI_UNAVAILABLE"


def test_unexpected_error_is_internal_error(client, monkeypatch):
    monkeypatch.setattr(main, "run_generation", MagicMock(side_effect=KeyError("boom")))
    done = _wait(client, _start_generate(client))
    assert done["error"] == {"code": "INTERNAL_ERROR", "message": "Unexpected server error."}


# --- cancel -------------------------------------------------------------------

def test_cancel_stops_further_ai_calls(api, client, fresh_jobs):
    # 8 sections: 5 calls start (the AI slots), then the job is cancelled.
    gate = Gate(FakeModel(make=_clean))
    api.messages.create.side_effect = gate
    job_id = _start_generate(client, _generate_payload(sections=8, target=8))
    try:
        deadline = time.monotonic() + WAIT_SECONDS
        while gate.calls < 5:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        time.sleep(0.05)
        assert gate.calls == 5

        response = client.delete(f"/jobs/{job_id}", headers=auth_headers())
        assert response.status_code == 200 and response.json()["status"] == "cancelled"
    finally:
        gate.opened.set()  # the 5 running calls may finish
    for thread in fresh_jobs.threads:
        thread.join(WAIT_SECONDS)
    assert gate.calls == 5  # no new call started after the cancel
    body = client.get(f"/jobs/{job_id}", headers=auth_headers()).json()
    assert body["status"] == "cancelled" and "result" not in body and "error" not in body


def test_cancelled_parse_job_stops_before_vision(client, fresh_jobs, vision, tmp_path, monkeypatch):
    started, release = threading.Event(), threading.Event()

    def slow_ocr(image):
        started.set()
        release.wait(WAIT_SECONDS)
        return "", 0, 0.8

    monkeypatch.setattr(iu, "ocr_image", slow_ocr)
    response = client.post("/parse/jobs", files={"file": ("notes.pdf", _pdf(tmp_path, image_pages=(1,)))},
                           headers=auth_headers())
    job_id = response.json()["job_id"]
    assert started.wait(WAIT_SECONDS)
    client.delete(f"/jobs/{job_id}", headers=auth_headers())
    release.set()
    for thread in fresh_jobs.threads:
        thread.join(WAIT_SECONDS)
    vision.messages.create.assert_not_called()
    assert client.get(f"/jobs/{job_id}", headers=auth_headers()).json()["status"] == "cancelled"


def test_cancel_of_finished_job_changes_nothing(api, client):
    api.messages.create.side_effect = FakeModel(make=_clean)
    job_id = _start_generate(client)
    _wait(client, job_id)
    body = client.delete(f"/jobs/{job_id}", headers=auth_headers()).json()
    assert body["status"] == "done" and "result" in body


# --- ownership, limits, expiry ------------------------------------------------

def test_other_user_gets_404(api, client):
    api.messages.create.side_effect = FakeModel(make=_clean)
    job_id = _start_generate(client)
    other = auth_headers(make_token(sub=random_user()))
    assert client.get(f"/jobs/{job_id}", headers=other).status_code == 404
    assert client.delete(f"/jobs/{job_id}", headers=other).status_code == 404
    assert client.get(f"/jobs/{job_id}", headers=other).json() == {"detail": "Job not found."}
    assert _wait(client, job_id)["status"] == "done"  # owner unaffected


def test_unknown_job_is_404_and_auth_is_required(client):
    assert client.get("/jobs/nope", headers=auth_headers()).status_code == 404
    assert client.get("/jobs/nope").status_code == 401
    assert client.post("/generate-questions/jobs", json=_generate_payload()).status_code == 401
    assert client.post("/parse/jobs", files={"file": ("a.pdf", b"x")}).status_code == 401


def test_third_running_job_gets_429(api, client, fresh_jobs):
    gate = Gate(FakeModel(make=_clean))
    api.messages.create.side_effect = gate
    try:
        first = _start_generate(client)
        _start_generate(client)
        response = client.post("/generate-questions/jobs", json=_generate_payload(), headers=auth_headers())
        assert response.status_code == 429
        assert response.json()["code"] == "TOO_MANY_JOBS"
        # Parse jobs share the limit; another user has their own.
        assert client.post("/parse/jobs", files={"file": ("a.png", _png(), "image/png")},
                           headers=auth_headers()).status_code == 429
        other = auth_headers(make_token(sub=random_user()))
        assert client.post("/generate-questions/jobs", json=_generate_payload(), headers=other).status_code == 202
        # Cancelling one frees a slot.
        client.delete(f"/jobs/{first}", headers=auth_headers())
        assert client.post("/generate-questions/jobs", json=_generate_payload(), headers=auth_headers()).status_code == 202
    finally:
        gate.opened.set()


def test_generate_jobs_count_toward_hourly_limit(api, client, fresh_jobs):
    api.messages.create.side_effect = FakeModel(make=_clean)
    for _ in range(auth.GENERATE_LIMIT_PER_HOUR - 1):
        auth.generate_limiter.hit(make_token.__defaults__[0])  # 19 earlier requests by the test user
    job_id = _start_generate(client)  # the 20th
    _wait(client, job_id)
    response = client.post("/generate-questions/jobs", json=_generate_payload(), headers=auth_headers())
    assert response.status_code == 429 and "20 per hour" in response.json()["detail"]
    assert client.post("/generate-questions", json=_generate_payload(), headers=auth_headers()).status_code == 429
    assert len(fresh_jobs._jobs) == 1  # the rejected request left no job behind


def test_jobs_expire_15_minutes_after_finishing(api, client, fresh_jobs):
    api.messages.create.side_effect = FakeModel(make=_clean)
    job_id = _start_generate(client)
    _wait(client, job_id)
    fresh_jobs.clock_control.now += jobs.JOB_TTL_SECONDS - 1
    assert client.get(f"/jobs/{job_id}", headers=auth_headers()).status_code == 200
    fresh_jobs.clock_control.now += 1
    assert client.get(f"/jobs/{job_id}", headers=auth_headers()).status_code == 404


def test_running_jobs_do_not_expire(api, client, fresh_jobs):
    gate = Gate(FakeModel(make=_clean))
    api.messages.create.side_effect = gate
    try:
        job_id = _start_generate(client)
        fresh_jobs.clock_control.now += jobs.MAX_RUNTIME_SECONDS - 1  # TTL only starts when a job ends
        assert client.get(f"/jobs/{job_id}", headers=auth_headers()).json()["status"] == "running"
    finally:
        gate.opened.set()


def test_job_logs_have_ids_and_no_content(api, client, caplog):
    import logging
    api.messages.create.side_effect = FakeModel(make=_clean)
    with caplog.at_level(logging.INFO, logger="utils.jobs"):
        job_id = _start_generate(client)
        _wait(client, job_id)
        for thread in jobs.store.threads:
            thread.join(WAIT_SECONDS)
    lines = [r.getMessage() for r in caplog.records if r.name == "utils.jobs"]
    assert lines[0].startswith(f"Job {job_id} started: generate for user ")
    assert any(f"Job {job_id}: stage checking_quality after" in line for line in lines)
    assert lines[-1].startswith(f"Job {job_id} done in ")
    assert not any("word" in line or "Priority" in line for line in lines)


def test_jobs_and_sync_requests_share_the_ai_slots(api, client, fresh_jobs):
    # A job holds all 5 AI slots; a sync request has to wait for one.
    gate = Gate(FakeModel(make=_clean))
    api.messages.create.side_effect = gate
    sync_result = {}
    try:
        _start_generate(client, _generate_payload(sections=8, target=8))
        deadline = time.monotonic() + WAIT_SECONDS
        while gate.calls < 5:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        worker = threading.Thread(target=lambda: sync_result.update(
            response=client.post("/generate-questions", json=_generate_payload(sections=1, target=2),
                                 headers=auth_headers(make_token(sub=random_user())))))
        worker.start()
        time.sleep(0.2)
        assert gate.calls == 5  # the sync request's call hasn't started
    finally:
        gate.opened.set()
    worker.join(WAIT_SECONDS)
    assert sync_result["response"].status_code == 200


# --- detail -------------------------------------------------------------------

def _details(history, job_id):
    return [h[6] for h in history if h[0] == job_id]


def test_parse_detail_for_pdf_counts_pages_and_images(client, fresh_jobs, vision, tmp_path):
    response = client.post("/parse/jobs", files={"file": ("notes.pdf", _pdf(tmp_path, pages=3, image_pages=(2, 3)))},
                           headers=auth_headers())
    job_id = response.json()["job_id"]
    done = _wait(client, job_id)
    assert done["detail"] == {"unit": "page", "pages_done": 3, "pages_total": 3, "images_done": 2, "images_total": 2}
    for key in ("pages_done", "images_done", "pages_total", "images_total"):
        values = [d[key] for d in _details(fresh_jobs.history, job_id)]
        assert values == sorted(values), (key, values)
    assert all(d["images_done"] <= d["images_total"] and d["pages_done"] <= d["pages_total"]
               for d in _details(fresh_jobs.history, job_id))


def test_parse_detail_while_images_are_in_progress(client, fresh_jobs, vision, tmp_path, monkeypatch):
    # OCR of the first image is held: pages are all read, no image is done yet.
    release, calls = threading.Event(), []

    def held_ocr(image):
        calls.append(1)
        release.wait(WAIT_SECONDS)
        return "", 0, 0.8

    monkeypatch.setattr(iu, "ocr_image", held_ocr)
    response = client.post("/parse/jobs", files={"file": ("notes.pdf", _pdf(tmp_path, pages=3, image_pages=(1, 2)))},
                           headers=auth_headers())
    job_id = response.json()["job_id"]
    try:
        body = _wait(client, job_id, until=lambda b: b["stage"] == "reading_images")
        assert body["detail"] == {"unit": "page", "pages_done": 3, "pages_total": 3, "images_done": 0, "images_total": 2}
        assert body["progress"] == {"current": 3, "total": 7}
    finally:
        release.set()
    assert _wait(client, job_id)["detail"]["images_done"] == 2


def _pptx_bytes(slides=2):
    import io
    from pptx import Presentation
    presentation = Presentation()
    for n in range(slides):
        slide = presentation.slides.add_slide(presentation.slide_layouts[1])
        slide.shapes.title.text = f"Slide {n}"
    buffer = io.BytesIO()
    presentation.save(buffer)
    return buffer.getvalue()


def _docx_bytes(paragraphs=4):
    import io
    from docx import Document
    document = Document()
    for n in range(paragraphs):
        document.add_paragraph(f"Paragraph {n} about scheduling.")
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


@pytest.mark.parametrize("name, data, unit, pages", [
    ("deck.pptx", _pptx_bytes(2), "slide", 2),
    ("notes.docx", _docx_bytes(4), "paragraph", 4),
    ("photo.png", _png(), "image", 1),
], ids=["pptx", "docx", "image"])
def test_parse_detail_unit_per_file_type(client, vision, name, data, unit, pages):
    response = client.post("/parse/jobs", files={"file": (name, data)}, headers=auth_headers())
    detail = _wait(client, response.json()["job_id"])["detail"]
    assert detail["unit"] == unit
    assert detail["pages_done"] == detail["pages_total"] == pages


def test_generate_detail_counts_sections_and_questions(api, client, fresh_jobs):
    gate = Gate(FakeModel(make=_clean))
    api.messages.create.side_effect = gate
    job_id = _start_generate(client, _generate_payload(sections=3, target=12))
    try:
        assert gate.first_call.wait(WAIT_SECONDS)
        running = client.get(f"/jobs/{job_id}", headers=auth_headers()).json()
        assert running["detail"] == {"sections_done": 0, "sections_total": 3, "questions_kept": 0, "target": 12}
    finally:
        gate.opened.set()
    done = _wait(client, job_id)
    assert done["detail"] == {"sections_done": 3, "sections_total": 3, "questions_kept": 12, "target": 12}
    assert done["questions_so_far"] == 12
    kept = [d["questions_kept"] for d in _details(fresh_jobs.history, job_id)]
    assert kept == sorted(kept)


def test_generate_detail_questions_kept_drops_at_checking_quality(api, client, fresh_jobs):
    # target 5 (no give-aways allowed): the repair fixes nothing, so all 5 are
    # dropped, then the top-up round replaces them.
    from test_answer_quality import _biased
    model = FakeModel(repair=lambda items: [], make=lambda n, k, call: _biased(n, k) if call == 1 else _clean(n, k))
    api.messages.create.side_effect = model
    job_id = _start_generate(client, _generate_payload(sections=1, target=5))
    done = _wait(client, job_id)
    assert done["status"] == "done"
    assert done["detail"] == {"sections_done": 1, "sections_total": 1, "questions_kept": 5, "target": 5}
    rows = [(h[2], h[6]["questions_kept"]) for h in fresh_jobs.history if h[0] == job_id]
    kept = [k for _stage, k in rows]
    first_five = kept.index(5)
    assert 0 in kept[first_five:]  # dropped after reaching 5, then refilled to 5
    assert ("checking_quality", 0) in rows
    # Sections don't count top-up calls; progress does.
    assert done["progress"] == {"current": 2, "total": 2}


# --- maximum runtime -----------------------------------------------------------

def test_job_running_too_long_times_out_and_frees_its_slot(api, client, fresh_jobs):
    gate = Gate(FakeModel(make=_clean))
    api.messages.create.side_effect = gate
    try:
        first = _start_generate(client, _generate_payload(sections=8, target=8))
        _start_generate(client)
        assert client.post("/generate-questions/jobs", json=_generate_payload(), headers=auth_headers()).status_code == 429

        fresh_jobs.clock_control.now += jobs.MAX_RUNTIME_SECONDS - 1
        assert client.get(f"/jobs/{first}", headers=auth_headers()).json()["status"] == "running"
        fresh_jobs.clock_control.now += 1
        body = client.get(f"/jobs/{first}", headers=auth_headers()).json()
        assert body["status"] == "failed"
        assert body["error"] == {"code": "JOB_TIMEOUT", "message": "This took too long. Please try again."}
        assert "result" not in body
        # Both slots are free again.
        assert client.post("/generate-questions/jobs", json=_generate_payload(), headers=auth_headers()).status_code == 202
        calls_at_timeout = gate.calls
    finally:
        gate.opened.set()
    for thread in fresh_jobs.threads:
        thread.join(WAIT_SECONDS)
    body = client.get(f"/jobs/{first}", headers=auth_headers()).json()
    assert body["status"] == "failed" and body["error"]["code"] == "JOB_TIMEOUT"  # late work discarded
    assert gate.calls <= calls_at_timeout + 5  # only the newly accepted job's calls started


def test_timed_out_job_starts_no_new_ai_calls(api, client, fresh_jobs):
    # Nobody polls: the job's own thread notices the timeout before its next call.
    gate = Gate(FakeModel(make=_clean))
    api.messages.create.side_effect = gate
    job_id = _start_generate(client, _generate_payload(sections=8, target=8))
    try:
        deadline = time.monotonic() + WAIT_SECONDS
        while gate.calls < 5:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        fresh_jobs.clock_control.now += jobs.MAX_RUNTIME_SECONDS
    finally:
        gate.opened.set()
    for thread in fresh_jobs.threads:
        thread.join(WAIT_SECONDS)
    assert gate.calls == 5
    job = fresh_jobs._jobs[job_id]  # read directly: no GET triggered the check
    assert job.status == "failed" and job.error["code"] == "JOB_TIMEOUT" and job.result is None


def test_timed_out_job_expires_15_minutes_after_the_timeout(api, client, fresh_jobs):
    gate = Gate(FakeModel(make=_clean))
    api.messages.create.side_effect = gate
    try:
        job_id = _start_generate(client)
        fresh_jobs.clock_control.now += jobs.MAX_RUNTIME_SECONDS
        assert client.get(f"/jobs/{job_id}", headers=auth_headers()).json()["status"] == "failed"
        fresh_jobs.clock_control.now += jobs.JOB_TTL_SECONDS - 1
        assert client.get(f"/jobs/{job_id}", headers=auth_headers()).status_code == 200
        fresh_jobs.clock_control.now += 1
        assert client.get(f"/jobs/{job_id}", headers=auth_headers()).status_code == 404
    finally:
        gate.opened.set()


def test_finished_jobs_are_not_timed_out(api, client, fresh_jobs):
    api.messages.create.side_effect = FakeModel(make=_clean)
    job_id = _start_generate(client)
    _wait(client, job_id)
    fresh_jobs.clock_control.now += jobs.MAX_RUNTIME_SECONDS + 1
    assert client.get(f"/jobs/{job_id}", headers=auth_headers()).json()["status"] == "done"


# --- image pre-scan -----------------------------------------------------------

def _rows(history, job_id):
    return [h for h in history if h[0] == job_id]


def _first_page_row(rows):
    """The first update in which a page count is reported."""
    return next(r for r in rows if r[6]["pages_total"] > 0)


def _images_totals_after_prescan(rows):
    first = next(i for i, r in enumerate(rows) if r[6]["pages_total"] > 0)
    return [r[6]["images_total"] for r in rows[first:]]


def test_images_total_is_set_before_the_first_page_is_reported(client, fresh_jobs, vision, tmp_path):
    response = client.post("/parse/jobs", files={"file": ("notes.pdf", _pdf(tmp_path, pages=3, image_pages=(2, 3)))},
                           headers=auth_headers())
    job_id = response.json()["job_id"]
    done = _wait(client, job_id)
    rows = _rows(fresh_jobs.history, job_id)
    first = _first_page_row(rows)
    assert first[6]["images_total"] == 2 and first[6]["pages_done"] == 0
    assert _images_totals_after_prescan(rows) == [2] * len(_images_totals_after_prescan(rows))
    assert done["detail"]["images_total"] == done["detail"]["images_done"] == 2


def test_images_total_is_0_for_a_text_only_file(client, fresh_jobs, vision, tmp_path):
    response = client.post("/parse/jobs", files={"file": ("notes.pdf", _pdf(tmp_path, pages=3, image_pages=()))},
                           headers=auth_headers())
    job_id = response.json()["job_id"]
    done = _wait(client, job_id)
    assert _first_page_row(_rows(fresh_jobs.history, job_id))[6]["images_total"] == 0
    assert set(_images_totals_after_prescan(_rows(fresh_jobs.history, job_id))) == {0}
    assert done["detail"]["images_total"] == done["detail"]["images_done"] == 0


def test_images_total_drops_when_repeated_images_are_skipped(client, fresh_jobs, vision, tmp_path):
    # Pages 1-3: text + the same logo (skipped as repeated). Page 4: text + a
    # real picture. Page 5: almost no text, so it is rendered whole (1 image).
    pdf = fitz.open()
    logo = _png(400, 300, seed=99)
    for n in range(1, 6):
        page = pdf.new_page()
        if n < 5:
            page.insert_textbox(fitz.Rect(72, 72, 540, 200), " ".join([f"page{n}word"] * 30))
        page.insert_image(fitz.Rect(72, 220, 372, 445), stream=logo if n <= 3 else _png(seed=n))
    path = tmp_path / "logos.pdf"
    pdf.save(path)

    response = client.post("/parse/jobs", files={"file": ("logos.pdf", path.read_bytes())}, headers=auth_headers())
    job_id = response.json()["job_id"]
    done = _wait(client, job_id)
    totals = _images_totals_after_prescan(_rows(fresh_jobs.history, job_id))
    assert totals[0] == 5                      # pre-scan: 3 logos + 1 picture + 1 rendered page
    assert totals[-1] == 2                     # what was actually read
    assert totals == sorted(totals, reverse=True)  # only ever goes down
    assert done["detail"]["images_done"] == 2
    assert all(r[6]["images_done"] <= r[6]["images_total"] for r in _rows(fresh_jobs.history, job_id))


def _pptx_with_pictures(count):
    import io
    from pptx import Presentation
    from pptx.util import Inches
    presentation = Presentation()
    for n in range(count):
        slide = presentation.slides.add_slide(presentation.slide_layouts[6])
        slide.shapes.add_picture(io.BytesIO(_png(seed=n)), Inches(1), Inches(1))
    presentation.slides.add_slide(presentation.slide_layouts[1]).shapes.title.text = "Text only"
    buffer = io.BytesIO()
    presentation.save(buffer)
    return buffer.getvalue()


def _docx_with_pictures(count):
    import io
    from docx import Document
    document = Document()
    for n in range(count):
        document.add_paragraph(f"Paragraph {n}.")
        document.add_picture(io.BytesIO(_png(seed=n)))
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


@pytest.mark.parametrize("name, data, expected", [
    ("deck.pptx", _pptx_with_pictures(2), 2),
    ("notes.docx", _docx_with_pictures(3), 3),
    ("photo.png", _png(), 1),
], ids=["pptx", "docx", "image"])
def test_prescan_counts_images_for_each_file_type(client, fresh_jobs, vision, name, data, expected):
    response = client.post("/parse/jobs", files={"file": (name, data)}, headers=auth_headers())
    job_id = response.json()["job_id"]
    done = _wait(client, job_id)
    assert _first_page_row(_rows(fresh_jobs.history, job_id))[6]["images_total"] == expected
    assert done["detail"]["images_total"] == done["detail"]["images_done"] == expected


def _in_job(fn):
    store = jobs.JobStore()
    job = store.create("u", "parse")
    saved = jobs.store
    jobs.store = store
    token = jobs._current.set(job)
    try:
        fn()
    finally:
        jobs._current.reset(token)
        jobs.store = saved
    return job


def test_images_total_never_goes_up_after_the_prescan():
    def work():
        jobs.images_expected(2)
        jobs.images_found(5)   # more than the pre-scan: not allowed to rise
        jobs.images_done(5)

    job = _in_job(work)
    assert job.detail["images_total"] == 2 and job.detail["images_done"] == 2


def test_images_total_drops_to_the_40_image_limit(vision, monkeypatch):
    from test_image_understanding import _ref, _section
    monkeypatch.setattr(iu, "ocr_image", lambda image: ("", 0, 0.8))

    def work():
        jobs.images_expected(45)
        iu.process_sections([_section(*[_ref(_png(200 + i, 160, seed=i)) for i in range(45)])])

    job = _in_job(work)
    assert job.detail["images_total"] == iu.MAX_KEPT_IMAGES_PER_FILE == 40
    assert job.detail["images_done"] == 40


def test_all_images_skipped_drops_images_total_to_0(vision):
    from test_image_understanding import _blank_png, _ref, _section

    def work():
        jobs.images_expected(3)
        iu.process_sections([_section("Text", *[_ref(_blank_png()) for _ in range(3)])])  # all under 2 KB

    assert _in_job(work).detail["images_total"] == 0
