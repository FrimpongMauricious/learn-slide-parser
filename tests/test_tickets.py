"""One-time generation tickets (utils/tickets.py). The work itself is stubbed: no AI, no OCR."""
import logging
import threading
import time

import pytest
from fastapi.testclient import TestClient

import main
from auth_helpers import TEST_USER_ID, auth_headers, make_ticket, make_token, random_user
from utils import auth, jobs, tickets

WAIT_SECONDS = 10
PARSE_BODY = {"filename": "notes.png", "file_type": "image", "slide_count": 0, "slides": []}
GENERATE_BODY = {"filename": "notes.pdf", "total_questions_generated": 0, "questions": [],
                 "requested_count": 10, "content_limited": True}
PAYLOAD = {"filename": "notes.pdf", "file_type": "pdf", "slide_count": 1,
           "slides": [{"slide_number": 1, "text": "Photosynthesis turns light into chemical energy."}]}


class Work:
    """Stands in for run_parse / run_generation: succeeds, fails or waits, as told."""

    def __init__(self, body):
        self.body, self.calls, self.fail = body, 0, False
        self.gate = threading.Event()
        self.gate.set()
        self.started = threading.Event()

    def __call__(self, *args, **kwargs):
        self.calls += 1
        self.started.set()
        assert self.gate.wait(WAIT_SECONDS)
        if self.fail:
            raise main.ServiceError(422, "PARSE_FAILED", "Could not read this file.")
        return self.body


@pytest.fixture(autouse=True)
def store(monkeypatch):
    store = jobs.JobStore()
    monkeypatch.setattr(jobs, "store", store)
    threads = []
    real_run = jobs.run
    monkeypatch.setattr(jobs, "run", lambda *a, **k: threads.append(real_run(*a, **k)) or threads[-1])
    store.threads = threads
    yield store
    for thread in threads:
        thread.join(WAIT_SECONDS)


@pytest.fixture
def parse_work(monkeypatch):
    work = Work(PARSE_BODY)
    monkeypatch.setattr(main, "run_parse", work)
    return work


@pytest.fixture
def generate_work(monkeypatch):
    work = Work(main.GenerateQuestionsResponse(**GENERATE_BODY))
    monkeypatch.setattr(main, "run_generation", work)
    return work


@pytest.fixture
def client():
    return TestClient(main.app)


def _headers(ticket, token=None):
    return auth_headers(token, ticket=ticket)


def _parse(client, ticket, path="/parse/jobs", token=None, name="notes.png"):
    return client.post(path, files={"file": (name, b"\x89PNG fake", "image/png")}, headers=_headers(ticket, token))


def _generate(client, ticket, path="/generate-questions/jobs", token=None):
    return client.post(path, json=PAYLOAD, headers=_headers(ticket, token))


def _finish(client, response):
    """Waits for the job the 202 started; returns its final status."""
    assert response.status_code == 202, response.json()
    job_id = response.json()["job_id"]
    deadline = time.monotonic() + WAIT_SECONDS
    while True:
        body = client.get(f"/jobs/{job_id}", headers=auth_headers(ticket=None)).json()
        if body["status"] != "running":
            return body["status"]
        assert time.monotonic() < deadline
        time.sleep(0.01)


def _assert_error(response, status, code):
    assert response.status_code == status, response.json()
    assert response.json()["code"] == code


ENDPOINTS = {
    "parse job": lambda c, t, **k: _parse(c, t, **k),
    "parse sync": lambda c, t, **k: _parse(c, t, path="/parse", **k),
    "generate job": lambda c, t, **k: _generate(c, t, **k),
    "generate sync": lambda c, t, **k: _generate(c, t, path="/generate-questions", **k),
}


@pytest.fixture(params=ENDPOINTS.values(), ids=ENDPOINTS.keys())
def call(request, parse_work, generate_work):
    return request.param


# --- errors ------------------------------------------------------------------------

def test_missing_ticket_is_403_ticket_required(client, call, parse_work, generate_work):
    response = call(client, None)
    assert response.status_code == 403
    assert response.json() == {"detail": "A generation ticket is required for this request.",
                               "code": "TICKET_REQUIRED"}
    assert parse_work.calls == generate_work.calls == 0
    assert jobs.store._jobs == {}


BAD_TICKETS = {
    "wrong secret": lambda: make_ticket(secret="another-secret-that-is-long-enough-1234567890"),
    "expired": lambda: make_ticket(expires_in=-60),
    "no exp": lambda: make_ticket(expires_in=None),
    "wrong audience": lambda: make_ticket(aud="learn-backend"),
    "access token as ticket": lambda: make_token(jti="abc", kind="UPLOAD"),  # no aud
    "another user's": lambda: make_ticket(sub=random_user()),
    "no jti": lambda: make_ticket(jti=None),
    "no kind": lambda: make_ticket(kind=None),
    "unknown kind": lambda: make_ticket(kind="PREMIUM"),
    "garbage": lambda: "not.a.jwt",
}


@pytest.mark.parametrize("ticket", BAD_TICKETS.values(), ids=BAD_TICKETS.keys())
def test_invalid_ticket_is_403_ticket_invalid(client, call, ticket, parse_work, generate_work):
    response = call(client, ticket())
    assert response.status_code == 403
    assert response.json() == {"detail": "This generation ticket is not valid for this request.",
                               "code": "TICKET_INVALID"}
    assert parse_work.calls == generate_work.calls == 0


@pytest.mark.parametrize("path", ["/parse/jobs", "/parse"])
def test_parse_needs_an_upload_ticket(client, path, parse_work):
    _assert_error(_parse(client, make_ticket(kind="REGENERATE"), path=path), 403, "TICKET_INVALID")
    assert parse_work.calls == 0


@pytest.mark.parametrize("path", ["/generate-questions/jobs", "/generate-questions"])
@pytest.mark.parametrize("kind", ["UPLOAD", "REGENERATE"])
def test_generate_takes_upload_or_regenerate_tickets(client, path, kind, generate_work):
    response = _generate(client, make_ticket(kind=kind), path=path)
    assert response.status_code in (200, 202)


def test_ticket_for_another_user_is_refused_even_if_signed(client, parse_work):
    # Bob's access token with Alice's ticket.
    bob = make_token(sub=random_user())
    _assert_error(_parse(client, make_ticket(sub=TEST_USER_ID), token=bob), 403, "TICKET_INVALID")


def test_ticket_is_not_an_access_token(client, parse_work):
    ticket = make_ticket()
    response = client.post("/parse/jobs", files={"file": ("a.png", b"x", "image/png")},
                           headers={"Authorization": f"Bearer {ticket}", "X-Generation-Ticket": ticket})
    assert response.status_code == 401
    assert client.get("/jobs/x", headers={"Authorization": f"Bearer {ticket}"}).status_code == 401
    assert parse_work.calls == 0


def test_require_user_refuses_any_token_with_an_audience():
    from fastapi import HTTPException
    from fastapi.security import HTTPAuthorizationCredentials
    credentials = HTTPAuthorizationCredentials(scheme="Bearer", credentials=make_token(aud="anything"))
    with pytest.raises(HTTPException) as error:
        auth.require_user(credentials)
    assert error.value.status_code == 401


def test_access_token_is_checked_before_the_ticket(client, parse_work):
    response = _parse(client, None, token=make_token(expires_in=-60))
    assert response.status_code == 401


# --- single use per step --------------------------------------------------------------

def test_one_ticket_starts_one_parse_and_one_generate(client, parse_work, generate_work):
    ticket = make_ticket(kind="UPLOAD")
    assert _finish(client, _parse(client, ticket)) == "done"
    assert _finish(client, _generate(client, ticket)) == "done"

    _assert_error(_parse(client, ticket), 409, "TICKET_USED")
    _assert_error(_parse(client, ticket, path="/parse"), 409, "TICKET_USED")  # sync counts as the same step
    _assert_error(_generate(client, ticket), 409, "TICKET_USED")
    _assert_error(_generate(client, ticket, path="/generate-questions"), 409, "TICKET_USED")
    assert parse_work.calls == generate_work.calls == 1
    assert _generate(client, make_ticket(kind="REGENERATE")).status_code == 202  # a new ticket works


def test_sync_endpoints_are_single_use_too(client, parse_work, generate_work):
    ticket = make_ticket()
    assert _parse(client, ticket, path="/parse").status_code == 200
    _assert_error(_parse(client, ticket, path="/parse"), 409, "TICKET_USED")
    assert _generate(client, ticket, path="/generate-questions").status_code == 200
    _assert_error(_generate(client, ticket, path="/generate-questions"), 409, "TICKET_USED")
    response = _parse(client, ticket, path="/parse")
    assert response.json() == {"detail": "This generation ticket has already been used.", "code": "TICKET_USED"}


def test_never_two_running_jobs_with_one_ticket(client, parse_work):
    parse_work.gate.clear()
    ticket = make_ticket()
    first = _parse(client, ticket)
    assert first.status_code == 202 and parse_work.started.wait(WAIT_SECONDS)
    _assert_error(_parse(client, ticket), 409, "TICKET_USED")
    parse_work.fail = True
    parse_work.gate.set()
    assert _finish(client, first) == "failed"
    assert _finish(client, _parse(client, ticket)) == "failed"  # the one retry
    assert parse_work.calls == 2


# --- one retry after a failure ----------------------------------------------------------

@pytest.mark.parametrize("step", ["parse", "generate"])
def test_one_retry_after_a_failed_job(client, step, parse_work, generate_work):
    start, work = (_parse, parse_work) if step == "parse" else (_generate, generate_work)
    ticket = make_ticket()
    work.fail = True
    assert _finish(client, start(client, ticket)) == "failed"
    assert _finish(client, start(client, ticket)) == "failed"   # Retry: same ticket
    _assert_error(start(client, ticket), 409, "TICKET_USED")      # no second retry
    assert work.calls == 2


def test_no_retry_after_success(client, parse_work):
    ticket = make_ticket()
    parse_work.fail = True
    assert _finish(client, _parse(client, ticket)) == "failed"
    parse_work.fail = False
    assert _finish(client, _parse(client, ticket)) == "done"
    _assert_error(_parse(client, ticket), 409, "TICKET_USED")


def test_retry_after_a_failed_sync_request(client, parse_work):
    ticket = make_ticket()
    parse_work.fail = True
    assert _parse(client, ticket, path="/parse").status_code == 422
    parse_work.fail = False
    assert _parse(client, ticket, path="/parse").status_code == 200
    _assert_error(_parse(client, ticket, path="/parse"), 409, "TICKET_USED")


def test_a_cancelled_job_can_be_retried_once(client, parse_work):
    parse_work.gate.clear()
    ticket = make_ticket()
    job_id = _parse(client, ticket).json()["job_id"]
    assert parse_work.started.wait(WAIT_SECONDS)
    assert client.delete(f"/jobs/{job_id}", headers=auth_headers(ticket=None)).json()["status"] == "cancelled"
    parse_work.gate.set()
    assert _finish(client, _parse(client, ticket)) == "done"
    _assert_error(_parse(client, ticket), 409, "TICKET_USED")


# --- requests refused before any work don't use the ticket ----------------------------

def test_unsupported_file_does_not_use_the_ticket(client, parse_work):
    ticket = make_ticket()
    response = client.post("/parse/jobs", files={"file": ("notes.txt", b"x", "text/plain")},
                           headers=_headers(ticket))
    assert response.status_code == 400
    assert _finish(client, _parse(client, ticket)) == "done"


def test_file_too_large_does_not_use_the_ticket(client, parse_work, monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_MB", 0)
    ticket = make_ticket()
    assert _parse(client, ticket).status_code == 413
    monkeypatch.setattr(main, "MAX_UPLOAD_MB", 20)
    assert _finish(client, _parse(client, ticket)) == "done"


@pytest.mark.parametrize("path", ["/generate-questions/jobs", "/generate-questions"])
def test_hourly_limit_still_applies_and_keeps_the_ticket(client, path, generate_work, monkeypatch):
    limiter = auth.RateLimiter(limit=1, window=3600)
    monkeypatch.setattr(auth, "generate_limiter", limiter)
    assert _generate(client, make_ticket(), path=path).status_code in (200, 202)
    ticket = make_ticket()
    assert _generate(client, ticket, path=path).status_code == 429   # valid ticket, but over the hour's limit
    limiter.reset()
    assert _generate(client, ticket, path=path).status_code in (200, 202)  # that ticket wasn't used


def test_too_many_jobs_does_not_use_the_ticket(client, parse_work, monkeypatch):
    monkeypatch.setattr(jobs, "MAX_RUNNING_JOBS_PER_USER", 0)
    ticket = make_ticket()
    assert _parse(client, ticket).status_code == 429
    monkeypatch.setattr(jobs, "MAX_RUNNING_JOBS_PER_USER", 2)
    assert _finish(client, _parse(client, ticket)) == "done"


# --- ENFORCE_TICKETS=false ----------------------------------------------------------------

def test_not_enforcing_allows_requests_without_a_ticket_with_a_warning(client, call, monkeypatch, caplog):
    monkeypatch.setenv("ENFORCE_TICKETS", "false")
    with caplog.at_level(logging.WARNING, logger="utils.tickets"):
        first, second = call(client, None), call(client, None)
    assert first.status_code in (200, 202) and second.status_code in (200, 202)
    warnings = [r for r in caplog.records if "without a generation ticket" in r.getMessage()]
    assert len(warnings) == 2 and all(r.levelno == logging.WARNING for r in warnings)


def test_not_enforcing_still_checks_a_ticket_that_is_sent(client, parse_work, monkeypatch):
    monkeypatch.setenv("ENFORCE_TICKETS", "false")
    _assert_error(_parse(client, make_ticket(expires_in=-60)), 403, "TICKET_INVALID")
    ticket = make_ticket()
    assert _finish(client, _parse(client, ticket)) == "done"
    _assert_error(_parse(client, ticket), 409, "TICKET_USED")


@pytest.mark.parametrize("value, expected", [(None, True), ("true", True), ("TRUE", True),
                                             ("false", False), ("0", False), ("off", False)])
def test_enforce_tickets_setting(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("ENFORCE_TICKETS", raising=False)
    else:
        monkeypatch.setenv("ENFORCE_TICKETS", value)
    assert tickets.enforcing() is expected


# --- the ledger ---------------------------------------------------------------------------

def test_uses_are_forgotten_once_the_ticket_expires():
    now = [1000.0]
    ledger = tickets.TicketLedger(clock=lambda: now[0])
    ticket = tickets.Ticket(jti="t1", user_id=TEST_USER_ID, kind="UPLOAD", exp=1600.0)
    ledger.claim(ticket, tickets.PARSE).finish(True)
    with pytest.raises(tickets.TicketError):
        ledger.claim(ticket, tickets.PARSE)
    now[0] = 1600.0
    ledger.claim(tickets.Ticket("t2", TEST_USER_ID, "UPLOAD", 2000.0), tickets.PARSE)  # purges
    assert ("t1", tickets.PARSE) not in ledger._uses and len(ledger._uses) == 1


def test_concurrent_claims_start_only_one_run():
    ledger = tickets.TicketLedger()
    ticket = tickets.Ticket("t", TEST_USER_ID, "UPLOAD", time.time() + 600)
    results, barrier = [], threading.Barrier(8)

    def attempt():
        barrier.wait()
        try:
            ledger.claim(ticket, tickets.PARSE)
            results.append("ok")
        except tickets.TicketError as exc:
            results.append(exc.code)

    threads = [threading.Thread(target=attempt) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(results) == ["TICKET_USED"] * 7 + ["ok"]
