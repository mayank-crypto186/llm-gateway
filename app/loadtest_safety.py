"""Explicit opt-in guard for local fake-provider load tests."""
from app.errors import GatewayError

PROTOCOL = "fake-only-v1"
HEADER = "X-Gateway-Loadtest"
_ORIGINS = ("http://fake-provider:9000", "http://127.0.0.1:9000")
_PROVIDER_CONFIG = {
    "groq": ("/v1", "fake-groq-only"),
    "gemini": ("/v1beta", "fake-gemini-only"),
}


def fake_provider_origin(name, base_url, api_key):
    """Return the exact approved origin; reject all other URLs and credentials."""
    suffix, dummy_key = _PROVIDER_CONFIG[name]
    if isinstance(base_url, str) and api_key == dummy_key:
        for origin in _ORIGINS:
            if base_url.rstrip("/") == origin + suffix:
                return origin
    return None


def validate_fake_settings(settings):
    if settings.loadtest_fake_only:
        for name in _PROVIDER_CONFIG:
            if getattr(settings, f"{name}_api_keys", None) is not None:
                raise ValueError("LOADTEST_FAKE_ONLY does not accept plural provider credentials")
            if not fake_provider_origin(
                name, getattr(settings, f"{name}_base_url"), getattr(settings, f"{name}_api_key")
            ):
                raise ValueError("LOADTEST_FAKE_ONLY requires local fake URLs and dummy keys for both providers")


def effective_fake_origins(state):
    """Use constructed adapters rather than only environment variables."""
    if getattr(state, "loadtest_fake_only", False) is not True:
        return None
    providers = getattr(state, "providers", {})
    if set(providers) != set(_PROVIDER_CONFIG):
        return None
    origins = {}
    for name, provider in providers.items():
        origin = fake_provider_origin(name, getattr(provider, "base_url", None), getattr(provider, "api_key", None))
        client = getattr(provider, "client", None)
        if not origin or getattr(client, "follow_redirects", True) or getattr(client, "trust_env", True):
            return None
        origins[name] = origin
    return origins


def require_fake_loadtest(request):
    """Marked requests cannot reach real providers, even after a restart."""
    marker = request.headers.get(HEADER)
    if marker is not None and (
        marker != PROTOCOL or effective_fake_origins(request.app.state) is None
    ):
        raise GatewayError(
            503, "Fake-only load-test mode is unavailable", "api_error", "loadtest_not_safe"
        )


async def verify_fake_provider(state, model):
    """Read the fake server's control endpoint, never generate a completion."""
    origins = effective_fake_origins(state)
    if origins is None:
        return False
    try:
        targets = state.router.resolve(model)
        if not targets or any(target.provider not in origins for target in targets):
            return False
        # Verify every configured provider, including possible fallback routes.
        checked = set()
        for name, origin in origins.items():
            if origin in checked:
                continue
            response = await state.providers[name].client.get(
                origin + "/_control", timeout=3, follow_redirects=False
            )
            if response.status_code != 200:
                return False
            body = response.json()
            if (
                not isinstance(body, dict)
                or not isinstance(body.get("behavior"), dict)
                or not isinstance(body.get("stats"), dict)
                or type(body["stats"].get("total")) is not int
            ):
                return False
            checked.add(origin)
    except Exception:
        # No response body, URL or credential is exposed on failure.
        return False
    return True
