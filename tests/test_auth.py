"""JWT auth and per-user rate limit. Mocked: no real API calls."""
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

import main
from auth_helpers import TEST_SECRET, auth_headers, make_token, random_user
from utils import auth

SHORT_SLIDES = {  # too short to quiz on: no AI call, 200 with no questions
    "filename": "lecture.pptx",
    "file_type": "pptx",
    "slide_count": 1,
    "slides": [{"slide_number": 1, "text": "Welcome"}],
}


@pytest.fixture
def ai(monkeypatch):
    client = MagicMock()
    monkeypatch.setattr(main, "get_ai_client", lambda: client)
    return client


def _generate(headers=None):
    return TestClient(main.app).post("/generate-questions", json=SHORT_SLIDES, headers=headers or {})


def _parse(headers=None):
    files = {"file": ("notes.txt", b"plain text", "text/plain")}  # unsupported: 400 once authenticated
    return TestClient(main.app).post("/parse", files=files, headers=headers or {})


def _assert_401(response):
    assert response.status_code == 401
    assert response.json() == {"detail": "Not authenticated"}
    assert response.headers["www-authenticate"] == "Bearer"


def test_health_is_public():
    response = TestClient(main.app).get("/health")
    assert response.status_code == 200


@pytest.mark.parametrize("call", [_generate, _parse])
def test_missing_token_is_401(call, ai):
    _assert_401(call())
    ai.messages.create.assert_not_called()


BAD_TOKENS = {
    "wrong secret": make_token(secret="another-secret-that-is-long-enough-1234567890"),
    "expired": make_token(expires_in=-60),
    "alg none": make_token(secret=None, algorithm="none"),
    "HS512": make_token(algorithm="HS512"),
    "no exp": make_token(expires_in=None),
    "no sub": make_token(sub=None),
    "sub not a UUID": make_token(sub="alice"),
    "garbage": "not.a.jwt",
}


@pytest.mark.parametrize("call", [_generate, _parse])
@pytest.mark.parametrize("token", BAD_TOKENS.values(), ids=BAD_TOKENS.keys())
def test_invalid_token_is_401(call, token, ai):
    _assert_401(call(auth_headers(token)))


@pytest.mark.parametrize("header", ["Basic dXNlcjpwYXNz", "Bearer", "Bearer ", make_token()])
def test_malformed_header_is_401(header, ai):
    _assert_401(_generate({"Authorization": header}))


def test_no_exp_token_really_has_no_exp():
    import jwt
    claims = jwt.decode(BAD_TOKENS["no exp"], TEST_SECRET, algorithms=["HS256"], options={"verify_exp": False})
    assert "exp" not in claims


def test_valid_token_is_accepted(ai):
    assert _generate(auth_headers()).status_code == 200
    assert _parse(auth_headers()).status_code == 400  # past auth, rejected for the file type


def test_missing_or_short_secret_refuses_requests(monkeypatch, ai):
    monkeypatch.delenv("JWT_SECRET")
    response = _generate(auth_headers())
    assert response.status_code == 500
    assert response.json() == {"detail": "Authentication is not configured on the server."}
    monkeypatch.setenv("JWT_SECRET", "short")
    assert _parse(auth_headers()).status_code == 500


def test_generate_limit_is_20_per_user_per_hour(ai):
    # A fresh ticket each time: the hourly limit is a second net behind tickets.
    for _ in range(auth.GENERATE_LIMIT_PER_HOUR):
        assert _generate(auth_headers()).status_code == 200
    response = _generate(auth_headers())
    assert response.status_code == 429
    detail = response.json()["detail"]
    assert "20 per hour" in detail and "Try again in about 60 minutes" in detail
    assert 3590 <= int(response.headers["retry-after"]) <= 3600

    # Other users have their own budget; /parse is not limited.
    assert _generate(auth_headers(make_token(sub=random_user()))).status_code == 200
    assert _parse(auth_headers()).status_code == 400


def test_rejected_tokens_do_not_use_the_limit(ai):
    for _ in range(30):
        _generate(auth_headers(make_token(expires_in=-60)))
    assert _generate(auth_headers()).status_code == 200


def test_limiter_window_slides():
    now = [0.0]
    limiter = auth.RateLimiter(limit=2, window=3600, clock=lambda: now[0])
    assert limiter.hit("u") is None
    now[0] = 1000
    assert limiter.hit("u") is None
    assert limiter.hit("u") == pytest.approx(2600)  # until the first hit leaves the window
    now[0] = 3600
    assert limiter.hit("u") is None  # first hit expired
    assert limiter.hit("u") == pytest.approx(1000)
