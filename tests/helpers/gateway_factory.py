
from contextlib import asynccontextmanager

import httpx

from app.config import settings
from app.main import app, require_api_key
from app.providers.groq import GroqProvider


@asynccontextmanager
async def make_gateway(
    provider_url: str,
    max_attempts: int = 3,
    base_delay: float = 0.05,
    max_delay: float = 0.5,
    timeout: float = 0.5,
    monkeypatch=None,
):
    """Run the real gateway against the fake provider."""

    if monkeypatch is not None:
        monkeypatch.setattr(settings, "retry_max_retries", max_attempts - 1)
        monkeypatch.setattr(settings, "retry_base_delay", base_delay)
        monkeypatch.setattr(settings, "retry_max_delay", max_delay)
        monkeypatch.setattr(settings, "provider_read_timeout", timeout)

    previous_providers = getattr(app.state, "providers", None)
    previous_override = app.dependency_overrides.get(require_api_key)

    provider = GroqProvider(
        api_key="test-key",
        base_url=f"{provider_url.rstrip('/')}/v1",
    )

    app.state.providers = {"groq": provider}
    app.dependency_overrides[require_api_key] = lambda: "test-key"

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            yield client

    finally:
        await provider.aclose()

        if previous_providers is not None:
            app.state.providers = previous_providers
        else:
            try:
                del app.state.providers
            except AttributeError:
                pass

        if previous_override is None:
            app.dependency_overrides.pop(require_api_key, None)
        else:
            app.dependency_overrides[require_api_key] = previous_override
