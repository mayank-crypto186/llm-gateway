import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from app.auth import ApiKey, require_api_key
from app.errors import register_error_handlers
from app.middleware import RequestIDMiddleware
from app.routes_models import router as models_router
from app.security import generate_api_key, hash_api_key
from app.config import settings
from app.main import app as fastapi_app
from app.router import Target, load_router
from app.breaker import InMemoryBreakerStore

class LegacyRouter:
    """Test shim that routes like the code did before the router existed:
    gemini* models go to Gemini, everything else to Groq. Tests that care
    about real routing (test_e2e.py, test_router.py) set their own router."""

    def resolve(self, name: str) -> list[Target]:
        provider = "gemini" if name.lower().startswith("gemini") else "groq"
        return [Target(provider, name)]


@pytest.fixture(autouse=True)
def default_router():
    fastapi_app.state.router = LegacyRouter()
    yield
class FakePool:
    """Mimics the asyncpg pool for the api_keys lookup. Only active keys are returned."""

    def __init__(self):
        self.rows = {}

    def add_key(self, raw_key, name="test-key", rate_limit_per_min=60, daily_budget_usd=None):
        self.rows[hash_api_key(raw_key)] = {
            "id": "11111111-1111-1111-1111-111111111111",
            "name": name,
            "rate_limit_per_min": rate_limit_per_min,
            "daily_budget_usd": daily_budget_usd,
        }

    async def fetchrow(self, query, key_hash):
        return self.rows.get(key_hash)


@pytest.fixture
def fake_pool():
    return FakePool()


@pytest.fixture
def valid_key(fake_pool):
    key = generate_api_key()
    fake_pool.add_key(key)
    return key


@pytest.fixture
def app(fake_pool):
    app = FastAPI()
    app.add_middleware(RequestIDMiddleware)
    register_error_handlers(app)
    app.include_router(models_router)
    app.state.db_pool = fake_pool
    app.state.router = load_router({"groq", "gemini"})

    @app.get("/whoami")
    async def whoami(key: ApiKey = Depends(require_api_key)):
        return {"name": key.name}

    return app


@pytest.fixture
def client(app):
    return TestClient(app)


@pytest.fixture
def auth_headers(valid_key):
    return {"Authorization": f"Bearer {valid_key}"}

# ---------- fake provider fixtures (Week 2) ----------
from tests.helpers.fake_provider_server import FakeProvider  # noqa: E402


@pytest.fixture(scope="session")
def _fake_provider_server():
    fake = FakeProvider()
    fake.start()
    yield fake
    fake.stop()


@pytest.fixture
def fake_provider(_fake_provider_server):
    """A running fake provider, reset to defaults before and after each test."""
    _fake_provider_server.reset()
    yield _fake_provider_server
    _fake_provider_server.reset()

@pytest.fixture(autouse=True)
def fast_retries(monkeypatch):
    """Retry without real waiting in every test."""
    monkeypatch.setattr(settings, "retry_base_delay", 0.0)

@pytest.fixture(autouse=True)
def fresh_breakers(monkeypatch):
    """Every test starts with an isolated breaker store."""
    monkeypatch.setattr(
        fastapi_app.state,
        "breaker_store",
        InMemoryBreakerStore(),
        raising=False,
    )

@pytest.fixture(autouse=True)
def no_tiktoken_downloads(monkeypatch):
    """The suite never downloads a tokenizer: the character heuristic is used."""
    monkeypatch.setattr(settings, "token_encoding", "")