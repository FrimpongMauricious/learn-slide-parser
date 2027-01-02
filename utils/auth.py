"""Authentication and per-user rate limiting.

The parser accepts the access tokens the Spring Boot backend issues (see the
backend's JwtService): HS256, signed with JWT_SECRET used as raw UTF-8 bytes,
the user's UUID in "sub", and a short "exp". Both services must use the same
JWT_SECRET value.
"""
import logging
import os
import threading
import time
import uuid
from collections import deque

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

logger = logging.getLogger(__name__)

JWT_ALGORITHM = "HS256"
MIN_SECRET_BYTES = 32  # the backend refuses shorter secrets too

GENERATE_LIMIT_PER_HOUR = 20
RATE_WINDOW_SECONDS = 3600

_bearer = HTTPBearer(auto_error=False)


def _not_authenticated() -> HTTPException:
    return HTTPException(
        status_code=401,
        detail="Not authenticated",
        headers={"WWW-Authenticate": "Bearer"},
    )


def _secret() -> str:
    """JWT_SECRET from the environment (.env). Read per request so tests can set it."""
    secret = os.getenv("JWT_SECRET", "")
    if len(secret.encode("utf-8")) < MIN_SECRET_BYTES:
        # A server misconfiguration, not the caller's fault: refuse every
        # request (fail closed) and say so in the log.
        logger.error("JWT_SECRET is missing or shorter than %d bytes; refusing request.", MIN_SECRET_BYTES)
        raise HTTPException(status_code=500, detail="Authentication is not configured on the server.")
    return secret


def require_user(credentials: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> str:
    """FastAPI dependency: verifies the Bearer access token and returns the user id ("sub")."""
    secret = _secret()
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise _not_authenticated()
    try:
        claims = jwt.decode(
            credentials.credentials,
            secret,
            algorithms=[JWT_ALGORITHM],
            options={"require": ["exp", "sub"]},
        )
        # Access tokens have no audience. Anything with one (e.g. a generation
        # ticket, aud="learn-parser") is not an access token. PyJWT refuses it
        # too when no audience is expected; checked here so that never depends
        # on a library default.
        if "aud" in claims:
            raise jwt.InvalidAudienceError("an access token has no audience")
        user_id = str(uuid.UUID(claims["sub"]))  # the backend always puts a UUID here
    except (jwt.InvalidTokenError, ValueError, TypeError) as exc:
        logger.info("Rejected token: %s", type(exc).__name__)
        raise _not_authenticated()
    return user_id


class RateLimiter:
    """In-memory sliding-window limit: at most `limit` hits per user per `window` seconds.

    Per process: counts reset on restart and are not shared between workers.
    """

    def __init__(self, limit: int, window: float, clock=time.monotonic):
        self.limit, self.window, self.clock = limit, window, clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def hit(self, user_id: str) -> float | None:
        """Records a request. Returns None if allowed, else seconds until the next one is allowed."""
        now = self.clock()
        with self._lock:
            hits = self._hits.setdefault(user_id, deque())
            while hits and hits[0] <= now - self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return hits[0] + self.window - now
            hits.append(now)
            return None

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


generate_limiter = RateLimiter(GENERATE_LIMIT_PER_HOUR, RATE_WINDOW_SECONDS)


def check_generate_limit(user_id: str) -> None:
    """Raises 429 when the user has used up their /generate-questions requests for the hour."""
    retry_after = generate_limiter.hit(user_id)
    if retry_after is None:
        return
    minutes = max(1, round(retry_after / 60))
    logger.warning("User %s hit the question generation limit.", user_id)
    raise HTTPException(
        status_code=429,
        detail=(
            f"Too many question generation requests: the limit is {GENERATE_LIMIT_PER_HOUR} per hour. "
            f"Try again in about {minutes} minute{'s' if minutes != 1 else ''}."
        ),
        headers={"Retry-After": str(max(1, int(retry_after + 0.999)))},
    )
