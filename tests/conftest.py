import pytest

from auth_helpers import TEST_SECRET
from utils import auth, tickets


@pytest.fixture(autouse=True)
def _auth_env(monkeypatch):
    """Every test runs with a known JWT_SECRET and a fresh rate limiter."""
    monkeypatch.setenv("JWT_SECRET", TEST_SECRET)
    monkeypatch.delenv("ENFORCE_TICKETS", raising=False)  # enforced, the default
    auth.generate_limiter.reset()
    tickets.ledger.reset()
    yield
    auth.generate_limiter.reset()
    tickets.ledger.reset()


@pytest.fixture(autouse=True)
def _no_memory_limit(monkeypatch):
    """The test process itself is large; tests of the limit lower it explicitly."""
    from utils import memory
    monkeypatch.setattr(memory, "MAX_RSS_MB", 100_000.0)
