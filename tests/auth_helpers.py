"""Test tokens shaped like the backend's access tokens (HS256, UUID sub, username, iat/exp)
and generation tickets (the same, plus aud="learn-parser", jti and kind)."""
import time
import uuid

import jwt

TEST_SECRET = "test-secret-for-the-parser-tests-0123456789abcdef"  # >= 32 bytes
TEST_USER_ID = "11111111-2222-3333-4444-555555555555"

_DEFAULT = object()


def make_token(sub=TEST_USER_ID, expires_in=900, secret=TEST_SECRET, algorithm="HS256", **claims):
    now = int(time.time())
    payload = {"sub": sub, "username": "tester", "iat": now, "exp": None if expires_in is None else now + expires_in, **claims}
    payload = {k: v for k, v in payload.items() if v is not None}
    return jwt.encode(payload, secret, algorithm=algorithm)


def make_ticket(sub=TEST_USER_ID, kind="UPLOAD", jti=_DEFAULT, aud="learn-parser", expires_in=600,
                secret=TEST_SECRET, **claims):
    """A generation ticket as the backend issues it; a new jti each call unless given."""
    jti = str(uuid.uuid4()) if jti is _DEFAULT else jti
    now = int(time.time())
    payload = {"sub": sub, "aud": aud, "jti": jti, "kind": kind, "iat": now,
               "exp": None if expires_in is None else now + expires_in, **claims}
    payload = {k: v for k, v in payload.items() if v is not None}
    return jwt.encode(payload, secret, algorithm="HS256")


def _sub_of(token):
    try:
        return jwt.decode(token, options={"verify_signature": False}).get("sub")
    except jwt.InvalidTokenError:
        return None


def auth_headers(token=None, ticket=_DEFAULT):
    """Authorization header, plus by default a fresh UPLOAD ticket for the token's user
    (ticket=None: no ticket header; a string: that ticket)."""
    token = token or make_token()
    headers = {"Authorization": f"Bearer {token}"}
    if ticket is _DEFAULT:
        sub = _sub_of(token)
        ticket = make_ticket(sub=sub) if sub else None
    if ticket is not None:
        headers["X-Generation-Ticket"] = ticket
    return headers


def random_user():
    return str(uuid.uuid4())
