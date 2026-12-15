"""Configure the real gateway endpoint against isolated fake providers."""

from contextlib import asynccontextmanager
import asyncio

import httpx

from app import main as gateway_main
from app.breaker import InMemoryBreakerStore
from app.provider_health import HealthTracker
from app.providers.gemini import GeminiProvider
from app.providers.groq import GroqProvider
from app.router import build_router


ROUTES = {
    "models": {
        "groq-model": "groq",
        "gemini-model": "gemini",
    },
    "groups": {
        "breaker-chain": [
            {"provider": "groq", "model": "groq-model"},
            {"provider": "gemini", "model": "gemini-model"},
        ],
    },
}


@asynccontextmanager
async def make_breaker_gateway(primary, secondary, store=None):
    """Exercise app.main's real handler, adapters, retries, fallback and breaker.

    Each fake service exposes its provider's protocol and gets an independent
    state instance. The real Groq and Gemini adapters are used end to end.
    """
    app = gateway_main.app
    old_state = {
        name: getattr(app.state, name, None)
        for name in ("providers", "router", "breaker_store", "health")
    }
    old_present = {
        name: hasattr(app.state, name)
        for name in ("providers", "router", "breaker_store", "health")
    }
    old_auth_override = app.dependency_overrides.get(gateway_main.require_api_key)
    providers = {
        "groq": GroqProvider(
            api_key="integration-test-key",
            base_url=f"{primary.base_url}/v1",
        ),
        "gemini": GeminiProvider(
            api_key="integration-test-key",
            base_url=f"{secondary.base_url}/v1beta",
        ),
    }
    app.state.providers = providers
    app.state.router = build_router(ROUTES, set(providers))
    app.state.breaker_store = store if store is not None else InMemoryBreakerStore()
    app.state.health = HealthTracker()
    app.dependency_overrides[gateway_main.require_api_key] = lambda: object()

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://gateway.test",
        ) as client:
            yield client
    finally:
        try:
            await asyncio_gather_close(providers)
        finally:
            if old_auth_override is None:
                app.dependency_overrides.pop(gateway_main.require_api_key, None)
            else:
                app.dependency_overrides[gateway_main.require_api_key] = old_auth_override
            for name, value in old_state.items():
                if old_present[name]:
                    setattr(app.state, name, value)
                else:
                    try:
                        delattr(app.state, name)
                    except AttributeError:
                        pass


async def asyncio_gather_close(providers):
    """Close all adapter clients, even if one close operation raises."""
    results = await asyncio.gather(
        *(provider.aclose() for provider in providers.values()),
        return_exceptions=True,
    )
    errors = [result for result in results if isinstance(result, BaseException)]
    if errors:
        raise errors[0]
