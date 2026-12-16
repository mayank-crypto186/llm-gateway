"""Run the production ASGI app with isolated test routes and provider clients."""

import asyncio
from contextlib import asynccontextmanager

import httpx
import pytest

from app.breaker import InMemoryBreakerStore
from app.config import settings
from app.main import app, require_api_key
from app.provider_health import HealthTracker
from app.providers.groq import GroqProvider
from app.router import build_router


@asynccontextmanager
async def real_gateway_client(providers, routes, *, store=None, base_url="http://test"):
    # ASGITransport does not run the DB/Redis lifespan. Supply the state used
    # by the real chat handler and restore the shared app after each scenario.
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(app.state, "providers", providers, raising=False)
            patch.setattr(app.state, "router", build_router(routes, set(providers)), raising=False)
            patch.setattr(app.state, "health", HealthTracker(), raising=False)
            patch.setattr(
                app.state, "breaker_store",
                store if store is not None else InMemoryBreakerStore(),
                raising=False,
            )
            patch.setitem(app.dependency_overrides, require_api_key, lambda: object())
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url=base_url
            ) as client:
                yield client
    finally:
        results = await asyncio.gather(
            *(provider.aclose() for provider in providers.values()),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result


@asynccontextmanager
async def make_gateway(
    provider_url: str,
    max_attempts: int = 3,
    base_delay: float = 0.05,
    max_delay: float = 0.5,
    timeout: float = 0.5,
    monkeypatch=None,
):
    """Route fake-model through the production router and Groq adapter."""
    with (monkeypatch or pytest.MonkeyPatch).context() as patch:
        patch.setattr(settings, "retry_max_retries", max_attempts - 1)
        patch.setattr(settings, "retry_base_delay", base_delay)
        patch.setattr(settings, "retry_max_delay", max_delay)
        patch.setattr(settings, "provider_read_timeout", timeout)
        provider = GroqProvider(
            api_key="test-key",
            base_url=f"{provider_url.rstrip('/')}/v1",
        )
        async with real_gateway_client(
            {"groq": provider}, {"models": {"fake-model": "groq"}}
        ) as client:
            yield client
