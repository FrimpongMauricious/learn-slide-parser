import pytest

from auth_helpers import TEST_SECRET
from utils import auth


@pytest.fixture(autouse=True)
def _auth_env(monkeypatch):
    """Every test runs with a known JWT_SECRET and a fresh rate limiter."""
    monkeypatch.setenv("JWT_SECRET", TEST_SECRET)
    auth.generate_limiter.reset()
    yield
    auth.generate_limiter.reset()
