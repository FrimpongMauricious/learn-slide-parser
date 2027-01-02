"""One-time generation tickets: the parser does AI work only with a valid one.

The backend issues a ticket per allowed generation (free users get a few per
day), so calling the parser directly can't get around the daily limit. A
ticket is a JWT signed with JWT_SECRET (HS256, like the access tokens) with
aud="learn-parser", sub=user id, jti=ticket id, kind ("UPLOAD" |
"REGENERATE") and exp. The app sends it in the X-Generation-Ticket header
next to the normal Authorization access token.

- parse needs kind UPLOAD; generate accepts UPLOAD or REGENERATE.
- Each ticket starts at most one parse and one generate ("steps"). If that
  run fails (or is cancelled, or times out), the same ticket may start the
  step once more, so the app's Retry works without a new ticket; never while
  a run of that step is still going, and never after one succeeded.
- Uses are remembered in memory until the ticket expires (one worker: a
  restart forgets them, as it forgets jobs).

Errors: no ticket 403 TICKET_REQUIRED; bad signature, expired, wrong
audience, another user's or wrong kind 403 TICKET_INVALID; already used 409
TICKET_USED. With ENFORCE_TICKETS=false (a short transition only), a request
without a ticket is allowed with a warning; a ticket that is sent is still
checked.
"""
import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Callable

import jwt
from fastapi import Depends, Header

from utils import auth

logger = logging.getLogger(__name__)

TICKET_HEADER = "X-Generation-Ticket"
TICKET_AUDIENCE = "learn-parser"
PARSE, GENERATE = "parse", "generate"
KINDS_FOR_STEP = {PARSE: {"UPLOAD"}, GENERATE: {"UPLOAD", "REGENERATE"}}
MAX_RUNS_PER_STEP = 2  # the first run, plus one retry after a failure

# Job statuses (utils.jobs) and the sync endpoints' outcomes.
RUNNING, DONE, FAILED = "running", "done", "failed"
_RETRYABLE = {"failed", "cancelled"}


class TicketError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def _required() -> TicketError:
    return TicketError(403, "TICKET_REQUIRED", "A generation ticket is required for this request.")


def _invalid() -> TicketError:
    return TicketError(403, "TICKET_INVALID", "This generation ticket is not valid for this request.")


def _used() -> TicketError:
    return TicketError(409, "TICKET_USED", "This generation ticket has already been used.")


def enforcing() -> bool:
    """ENFORCE_TICKETS (default true). Read per request so tests can set it."""
    return os.getenv("ENFORCE_TICKETS", "true").strip().lower() not in ("false", "0", "no", "off")


@dataclass(frozen=True)
class Ticket:
    jti: str
    user_id: str
    kind: str
    exp: float  # epoch seconds


def verify(token: str, user_id: str, step: str) -> Ticket:
    """Checks signature, exp, audience, owner and kind. Raises TicketError (TICKET_INVALID)."""
    secret = auth._secret()
    try:
        claims = jwt.decode(
            token, secret, algorithms=[auth.JWT_ALGORITHM], audience=TICKET_AUDIENCE,
            options={"require": ["exp", "sub", "jti", "aud"]},
        )
        owner = str(uuid.UUID(str(claims["sub"])))
    except (jwt.InvalidTokenError, ValueError, TypeError) as exc:
        logger.info("Rejected generation ticket: %s", type(exc).__name__)
        raise _invalid()
    jti, kind = claims["jti"], claims.get("kind")
    if owner != user_id:
        logger.warning("User %s sent a generation ticket issued to another user.", user_id)
        raise _invalid()
    if not isinstance(jti, str) or not jti:
        logger.info("Rejected generation ticket: bad jti")
        raise _invalid()
    if kind not in KINDS_FOR_STEP[step]:
        logger.info("Rejected generation ticket %s: kind %r can't start %s.", jti, kind, step)
        raise _invalid()
    return Ticket(jti=jti, user_id=owner, kind=kind, exp=float(claims["exp"]))


def _ticket_dependency(step: str):
    def dependency(
        user_id: str = Depends(auth.require_user),
        token: str | None = Header(None, alias=TICKET_HEADER),
    ) -> Ticket | None:
        """The verified ticket, or None when none was sent and ENFORCE_TICKETS is off."""
        if not token:
            if enforcing():
                raise _required()
            logger.warning("%s request from user %s without a generation ticket allowed "
                           "(ENFORCE_TICKETS=false).", step, user_id)
            return None
        return verify(token, user_id, step)
    return dependency


parse_ticket = _ticket_dependency(PARSE)
generate_ticket = _ticket_dependency(GENERATE)


@dataclass
class _Use:
    """Runs of one step with one ticket. The latest run's status comes from its
    job, or is set directly by a sync request."""
    runs: int
    exp: float
    status: str = RUNNING
    job: object | None = None  # a utils.jobs.Job

    def current_status(self) -> str:
        return self.job.status if self.job is not None else self.status


class Claim:
    """One run of a step with a ticket. Attach its job, or finish() it (sync)."""

    def __init__(self, ledger: "TicketLedger", key: tuple[str, str], use: _Use, previous: _Use | None):
        self._ledger, self._key, self._use, self._previous = ledger, key, use, previous

    def attach(self, job) -> None:
        """The run is this job: its status decides whether a retry is allowed."""
        with self._ledger._lock:
            self._use.job = job

    def finish(self, succeeded: bool) -> None:
        with self._ledger._lock:
            self._use.status = DONE if succeeded else FAILED

    def release(self) -> None:
        """The run never started (e.g. rejected by a rate limit): give the use back."""
        self._ledger._restore(self._key, self._use, self._previous)


class TicketLedger:
    """In-memory record of which ticket started which step, kept until the ticket expires."""

    def __init__(self, clock: Callable[[], float] = time.time):
        self.clock = clock
        self._uses: dict[tuple[str, str], _Use] = {}
        self._lock = threading.Lock()

    def _purge(self) -> None:
        now = self.clock()
        for key in [k for k, use in self._uses.items() if use.exp <= now]:
            del self._uses[key]

    def claim(self, ticket: Ticket, step: str) -> Claim:
        """Starts a run of `step` with the ticket. Raises TicketError (TICKET_USED)."""
        key = (ticket.jti, step)
        with self._lock:
            self._purge()
            previous = self._uses.get(key)
            if previous is not None:
                status = previous.current_status()
                if status not in _RETRYABLE or previous.runs >= MAX_RUNS_PER_STEP:
                    logger.warning("User %s reused generation ticket %s for %s (last run %s).",
                                   ticket.user_id, ticket.jti, step, status)
                    raise _used()
            use = _Use(runs=(previous.runs if previous else 0) + 1, exp=ticket.exp)
            self._uses[key] = use
        if previous is not None:
            logger.info("Generation ticket %s: retrying %s after a %s run.", ticket.jti, step, status)
        return Claim(self, key, use, previous)

    def _restore(self, key, use: _Use, previous: _Use | None) -> None:
        with self._lock:
            if self._uses.get(key) is not use:
                return
            if previous is None:
                del self._uses[key]
            else:
                self._uses[key] = previous

    def reset(self) -> None:
        with self._lock:
            self._uses.clear()


ledger = TicketLedger()


def claim(ticket: Ticket | None, step: str) -> Claim | None:
    """ledger.claim, or None when the request has no ticket (ENFORCE_TICKETS=false)."""
    return ledger.claim(ticket, step) if ticket is not None else None
