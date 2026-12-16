"""Configure the real gateway endpoint against isolated fake providers."""

from contextlib import asynccontextmanager

from app.providers.gemini import GeminiProvider
from app.providers.groq import GroqProvider
from tests.helpers.gateway_factory import real_gateway_client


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
    async with real_gateway_client(
        providers, ROUTES, store=store, base_url="http://gateway.test"
    ) as client:
        yield client
