import httpx
import pytest
import respx

from app.config import settings
from app.providers.base import ProviderError
from app.providers.groq import GroqProvider
from app.schemas import ChatCompletionRequest, ChatMessage

BASE = "https://api.groq.com/openai/v1"

OK_BODY = {
    "id": "chatcmpl-123",
    "object": "chat.completion",
    "created": 1700000000,
    "model": "llama-3.1-8b-instant",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello!"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
}


def make_req() -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="llama-3.1-8b-instant",
        messages=[ChatMessage(role="user", content="hi")],
    )


@pytest.mark.asyncio
@respx.mock
async def test_chat_success():
    respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=OK_BODY)
    )
    provider = GroqProvider(api_key="test-key", base_url=BASE)
    resp = await provider.chat(make_req())
    assert resp.choices[0].message.content == "Hello!"
    assert resp.usage.total_tokens == 7
    await provider.aclose()


@pytest.mark.asyncio
@respx.mock
async def test_missing_api_key_fails_fast(monkeypatch):
    # Make sure a real key in .env can't leak into this test.
    monkeypatch.setattr(settings, "groq_api_key", "")
    route = respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=OK_BODY)
    )
    provider = GroqProvider(base_url=BASE)
    with pytest.raises(ProviderError) as exc:
        await provider.chat(make_req())
    assert exc.value.status_code == 500
    assert exc.value.code == "missing_api_key"
    assert exc.value.retryable is False
    assert not route.called
    await provider.aclose()


@pytest.mark.asyncio
@respx.mock
async def test_rate_limit_is_retryable():
    respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(429, json={"error": {"message": "slow down"}})
    )
    provider = GroqProvider(api_key="test-key", base_url=BASE)
    with pytest.raises(ProviderError) as exc:
        await provider.chat(make_req())
    assert exc.value.status_code == 429
    assert exc.value.retryable is True
    await provider.aclose()


@pytest.mark.asyncio
@respx.mock
async def test_server_error_is_retryable():
    respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(500, json={"error": {"message": "boom"}})
    )
    provider = GroqProvider(api_key="test-key", base_url=BASE)
    with pytest.raises(ProviderError) as exc:
        await provider.chat(make_req())
    assert exc.value.code == "provider_error"
    assert exc.value.retryable is True
    await provider.aclose()


@pytest.mark.asyncio
@respx.mock
async def test_bad_key_is_not_retryable():
    respx.post(f"{BASE}/chat/completions").mock(
        return_value=httpx.Response(401, json={"error": {"message": "bad key"}})
    )
    provider = GroqProvider(api_key="wrong", base_url=BASE)
    with pytest.raises(ProviderError) as exc:
        await provider.chat(make_req())
    assert exc.value.code == "provider_auth_error"
    assert exc.value.retryable is False
    await provider.aclose()


@pytest.mark.asyncio
@respx.mock
async def test_timeout_maps_to_504():
    respx.post(f"{BASE}/chat/completions").mock(
        side_effect=httpx.ConnectTimeout("timed out")
    )
    provider = GroqProvider(api_key="test-key", base_url=BASE)
    with pytest.raises(ProviderError) as exc:
        await provider.chat(make_req())
    assert exc.value.status_code == 504
    assert exc.value.retryable is True
    await provider.aclose()