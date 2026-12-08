import httpx
import pytest
import respx

from app.config import settings
from app.providers.base import (
    ProviderError,
    error_from_httpx,
    error_from_status,
    make_timeout,
)
from app.providers.gemini import GeminiProvider
from app.providers.groq import GroqProvider
from app.schemas import ChatCompletionRequest, ChatMessage

GROQ_BASE = "https://api.groq.com/openai/v1"
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_URL = f"{GEMINI_BASE}/models/gemini-test:generateContent"


def req_for(model: str) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model=model, messages=[ChatMessage(role="user", content="hi")]
    )


# ---------- status mapping ----------
@pytest.mark.parametrize(
    "upstream, status, code, retryable, err_type",
    [
        (401, 502, "provider_auth_error", False, "api_error"),
        (403, 502, "provider_auth_error", False, "api_error"),
        (429, 429, "provider_rate_limited", True, "rate_limit_error"),
        (500, 502, "provider_error", True, "api_error"),
        (503, 502, "provider_error", True, "api_error"),
        (504, 504, "provider_timeout", True, "timeout_error"),
        (408, 504, "provider_timeout", True, "timeout_error"),
        (400, 400, "provider_bad_request", False, "invalid_request_error"),
        (404, 404, "provider_bad_request", False, "invalid_request_error"),
    ],
)
def test_status_mapping(upstream, status, code, retryable, err_type):
    err = error_from_status("groq", upstream, "boom")
    assert err.status_code == status
    assert err.code == code
    assert err.retryable is retryable
    assert err.type == err_type
    assert err.provider == "groq"
    assert err.upstream_status == upstream


# ---------- network-level mapping ----------
def test_connect_timeout_message_and_flags():
    err = error_from_httpx("gemini", httpx.ConnectTimeout("x"))
    assert (err.status_code, err.code, err.retryable) == (504, "provider_timeout", True)
    assert "connecting" in err.message


def test_read_timeout_message_and_flags():
    err = error_from_httpx("gemini", httpx.ReadTimeout("x"))
    assert (err.status_code, err.code, err.retryable) == (504, "provider_timeout", True)
    assert "waiting for a response" in err.message


def test_connection_failure_is_unreachable_and_retryable():
    err = error_from_httpx("groq", httpx.ConnectError("refused"))
    assert (err.status_code, err.code, err.retryable) == (502, "provider_unreachable", True)
    assert "refused" not in err.message  # no internal details leaked


# ---------- standard error body ----------
def test_error_body_shape():
    err = ProviderError(504, "provider_timeout", "slow", True, "gemini")
    assert err.to_dict() == {
        "error": {
            "message": "slow",
            "type": "timeout_error",
            "code": "provider_timeout",
            "provider": "gemini",
        }
    }


def test_error_body_omits_provider_when_unknown():
    err = ProviderError(400, "unsupported_parameter", "nope")
    assert "provider" not in err.to_dict()["error"]
    assert err.to_dict()["error"]["type"] == "invalid_request_error"


# ---------- timeouts ----------
def test_make_timeout_uses_settings(monkeypatch):
    monkeypatch.setattr(settings, "provider_connect_timeout", 1.5)
    monkeypatch.setattr(settings, "provider_read_timeout", 12.0)
    t = make_timeout()
    assert t.connect == 1.5
    assert t.read == 12.0
    assert make_timeout(7.0).read == 7.0


@pytest.mark.asyncio
@respx.mock
async def test_groq_read_timeout_is_normalized():
    respx.post(f"{GROQ_BASE}/chat/completions").mock(
        side_effect=httpx.ReadTimeout("slow")
    )
    provider = GroqProvider(api_key="k", base_url=GROQ_BASE)
    with pytest.raises(ProviderError) as exc:
        await provider.chat(req_for("llama-test"))
    assert exc.value.status_code == 504
    assert exc.value.code == "provider_timeout"
    assert exc.value.provider == "groq"
    assert exc.value.retryable is True
    await provider.aclose()


@pytest.mark.asyncio
@respx.mock
async def test_gemini_connect_error_is_normalized():
    respx.post(GEMINI_URL).mock(side_effect=httpx.ConnectError("refused"))
    provider = GeminiProvider(api_key="k", base_url=GEMINI_BASE)
    with pytest.raises(ProviderError) as exc:
        await provider.chat(req_for("gemini-test"))
    assert exc.value.code == "provider_unreachable"
    assert exc.value.provider == "gemini"
    assert exc.value.retryable is True
    await provider.aclose()


@pytest.mark.asyncio
@respx.mock
async def test_gemini_http_error_carries_upstream_status():
    body = {"error": {"code": 503, "message": "high demand", "status": "UNAVAILABLE"}}
    respx.post(GEMINI_URL).mock(return_value=httpx.Response(503, json=body))
    provider = GeminiProvider(api_key="k", base_url=GEMINI_BASE)
    with pytest.raises(ProviderError) as exc:
        await provider.chat(req_for("gemini-test"))
    assert exc.value.status_code == 502
    assert exc.value.upstream_status == 503
    assert exc.value.provider == "gemini"
    await provider.aclose()