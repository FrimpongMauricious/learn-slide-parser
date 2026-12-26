"""Test tokens shaped like the backend's access tokens (HS256, UUID sub, username, iat/exp)."""
import time
import uuid

import jwt

TEST_SECRET = "test-secret-for-the-parser-tests-0123456789abcdef"  # >= 32 bytes
TEST_USER_ID = "11111111-2222-3333-4444-555555555555"


def make_token(sub=TEST_USER_ID, expires_in=900, secret=TEST_SECRET, algorithm="HS256", **claims):
    now = int(time.time())
    payload = {"sub": sub, "username": "tester", "iat": now, "exp": None if expires_in is None else now + expires_in, **claims}
    payload = {k: v for k, v in payload.items() if v is not None}
    return jwt.encode(payload, secret, algorithm=algorithm)


def auth_headers(token=None):
    return {"Authorization": f"Bearer {token or make_token()}"}


def random_user():
    return str(uuid.uuid4())
