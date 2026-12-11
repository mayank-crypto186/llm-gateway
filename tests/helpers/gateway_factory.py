"""THE ONE PLACE to switch the retry tests from the reference gateway to the real one.

Default: the reference gateway (so the tests run green today).
When Person A's retries are merged, replace the body of make_gateway() with something like:

    from app.main import create_app            # or however the real app is built
    app = create_app(provider_base_url=provider_url, retry_max_attempts=max_attempts,
                     retry_base_delay=base_delay, retry_max_delay=max_delay, provider_timeout=timeout)
    return TestClient(app)

Ask Person A for the names of the retry/timeout settings (env vars or constructor args).
"""
from fastapi.testclient import TestClient

from tests.reference_gateway import create_reference_app


def make_gateway(provider_url: str, max_attempts: int = 3, base_delay: float = 0.05,
                 max_delay: float = 0.5, timeout: float = 0.5) -> TestClient:
    app = create_reference_app(provider_url, max_attempts=max_attempts, base_delay=base_delay,
                               max_delay=max_delay, timeout=timeout)
    return TestClient(app)
