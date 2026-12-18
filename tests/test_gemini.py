import json

import httpx
import pytest
import respx

from app.config import settings
from app.providers.base import ProviderError
from app.providers.gemini import GeminiProvider, build_payload
from app.schemas import ChatCompletionRequest, ChatMessage

BASE = "https://generativelanguage.googleapis.com/v1beta"
URL = f"{BASE}/models/gemini-test:generateContent"

OK_BODY = {
    "candidates": [
        {
            "content": {
                "role": "model",
                "parts": [{"text": "Hello!"}],
            },
            "finishReason": "STOP",
        }
    ],
    "usageMetadata": {
        "promptTokenCount": 5,
        "candidatesTokenCount": 2,
        "totalTokenCount": 7,
    },
}


def make_req(**kwargs) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="gemini-test",
        messages=[ChatMessage(role="user", content="hi")],
        **kwargs,
    )


# ---------- Translation ----------

def test_build_payload_translates_roles_and_system():
    req = ChatCompletionRequest(
        model="gemini-test",
        messages=[
            ChatMessage(role="system", content="Be brief."),
            ChatMessage(role="user", content="Hi"),
            ChatMessage(role="assistant", content="Hello"),
            ChatMessage(role="user", content="Bye"),
        ],
        temperature=0.2,
        max_tokens=50,
        stop="END",
    )

    p = build_payload(req)

    assert p["systemInstruction"] == {
        "parts": [{"text": "Be brief."}]
    }

    assert [c["role"] for c in p["contents"]] == [
        "user",
        "model",
        "user",
    ]

    assert p["generationConfig"] == {
        "temperature": 0.2,
        "maxOutputTokens": 50,
        "stopSequences": ["END"],
    }


def test_text_parts_list_is_accepted():
    req = ChatCompletionRequest(
        model="gemini-test",
        messages=[
            ChatMessage(
                role="user",
                content=[
                    {"type": "text", "text": "line one"},
                    {"type": "text", "text": "line two"},
                ],
            )
        ],
    )

    p = build_payload(req)

    assert (
        p["contents"][0]["parts"][0]["text"]
        == "line one\nline two"
    )


# ---------- Unsupported input ----------

@pytest.mark.asyncio
@respx.mock
async def test_image_part_is_rejected_before_any_request():
    route = respx.post(URL).mock(
        return_value=httpx.Response(200, json=OK_BODY)
    )

    req = ChatCompletionRequest(
        model="gemini-test",
        messages=[
            ChatMessage(
                role="user",
                content=[
                    {
                        "type": "text",
                        "text": "What is in this picture?",
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "https://example.com/cat.png"
                        },
                    },
                ],
            )
        ],
    )

    provider = GeminiProvider(
        api_key="test-key",
        base_url=BASE,
    )

    try:
        with pytest.raises(ProviderError) as exc:
            await provider.chat(req)

        assert exc.value.status_code == 400
        assert exc.value.code == "unsupported_content"
        assert exc.value.retryable is False
        assert not route.called

    finally:
        await provider.aclose()


@pytest.mark.asyncio
@respx.mock
async def test_tool_message_is_rejected_before_any_request():
    route = respx.post(URL).mock(
        return_value=httpx.Response(200, json=OK_BODY)
    )

    req = ChatCompletionRequest(
        model="gemini-test",
        messages=[
            ChatMessage(
                role="user",
                content="What's the weather?",
            ),
            ChatMessage(
                role="tool",
                content='{"temp": 21}',
            ),
        ],
    )

    provider = GeminiProvider(
        api_key="test-key",
        base_url=BASE,
    )

    try:
        with pytest.raises(ProviderError) as exc:
            await provider.chat(req)

        assert exc.value.status_code == 400
        assert exc.value.code == "unsupported_message_role"
        assert exc.value.retryable is False
        assert not route.called

    finally:
        await provider.aclose()


@pytest.mark.asyncio
@respx.mock
async def test_n_greater_than_one_is_rejected():
    route = respx.post(URL).mock(
        return_value=httpx.Response(200, json=OK_BODY)
    )

    provider = GeminiProvider(
        api_key="test-key",
        base_url=BASE,
    )

    try:
        with pytest.raises(ProviderError) as exc:
            await provider.chat(make_req(n=2))

        assert exc.value.status_code == 400
        assert exc.value.code == "unsupported_parameter"
        assert exc.value.retryable is False
        assert not route.called

    finally:
        await provider.aclose()


# ---------- Missing API key ----------

@pytest.mark.asyncio
@respx.mock
async def test_missing_api_key_fails_fast(monkeypatch):
    monkeypatch.setattr(settings, "gemini_api_key", "")

    route = respx.post(URL).mock(
        return_value=httpx.Response(200, json=OK_BODY)
    )

    provider = GeminiProvider(base_url=BASE)

    try:
        with pytest.raises(ProviderError) as exc:
            await provider.chat(make_req())

        assert exc.value.status_code == 500
        assert exc.value.code == "missing_api_key"
        assert exc.value.retryable is False
        assert not route.called

    finally:
        await provider.aclose()


# ---------- Successful call ----------

@pytest.mark.asyncio
@respx.mock
async def test_chat_success_translates_response():
    route = respx.post(URL).mock(
        return_value=httpx.Response(200, json=OK_BODY)
    )

    provider = GeminiProvider(
        api_key="test-key",
        base_url=BASE,
    )

    try:
        resp = await provider.chat(make_req())

        assert resp.choices[0].message.content == "Hello!"
        assert resp.choices[0].finish_reason == "stop"
        assert resp.usage.prompt_tokens == 5
        assert resp.usage.completion_tokens == 2
        assert resp.usage.total_tokens == 7
        assert resp.model == "gemini-test"

        sent = json.loads(route.calls.last.request.content)

        assert sent["contents"][0]["parts"][0]["text"] == "hi"

        assert (
            route.calls.last.request.headers["x-goog-api-key"]
            == "test-key"
        )

    finally:
        await provider.aclose()


@pytest.mark.asyncio
@respx.mock
async def test_max_tokens_maps_to_length():
    body = {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [{"text": "Cut off"}],
                },
                "finishReason": "MAX_TOKENS",
            }
        ]
    }

    respx.post(URL).mock(
        return_value=httpx.Response(200, json=body)
    )

    provider = GeminiProvider(
        api_key="test-key",
        base_url=BASE,
    )

    try:
        resp = await provider.chat(make_req())

        assert resp.choices[0].finish_reason == "length"

    finally:
        await provider.aclose()


# ---------- Provider errors ----------

@pytest.mark.asyncio
@respx.mock
async def test_blocked_prompt_is_not_retryable():
    body = {
        "promptFeedback": {
            "blockReason": "SAFETY",
        }
    }

    respx.post(URL).mock(
        return_value=httpx.Response(200, json=body)
    )

    provider = GeminiProvider(
        api_key="test-key",
        base_url=BASE,
    )

    try:
        with pytest.raises(ProviderError) as exc:
            await provider.chat(make_req())

        assert exc.value.code == "content_blocked"
        assert exc.value.retryable is False

    finally:
        await provider.aclose()


@pytest.mark.asyncio
@respx.mock
async def test_overloaded_503_is_retryable():
    body = {
        "error": {
            "code": 503,
            "message": "high demand",
            "status": "UNAVAILABLE",
        }
    }

    respx.post(URL).mock(
        return_value=httpx.Response(503, json=body)
    )

    provider = GeminiProvider(
        api_key="test-key",
        base_url=BASE,
    )

    try:
        with pytest.raises(ProviderError) as exc:
            await provider.chat(make_req())

        assert exc.value.code == "provider_error"
        assert exc.value.retryable is True

    finally:
        await provider.aclose()


@pytest.mark.asyncio
@respx.mock
async def test_bad_key_400_maps_to_auth_error():
    body = {
        "error": {
            "code": 400,
            "message": (
                "API key not valid. Please pass a valid API key."
            ),
        }
    }

    respx.post(URL).mock(
        return_value=httpx.Response(400, json=body)
    )

    provider = GeminiProvider(
        api_key="wrong",
        base_url=BASE,
    )

    try:
        with pytest.raises(ProviderError) as exc:
            await provider.chat(make_req())

        assert exc.value.code == "provider_auth_error"
        assert exc.value.retryable is False

    finally:
        await provider.aclose()


@pytest.mark.asyncio
@respx.mock
async def test_timeout_maps_to_504():
    respx.post(URL).mock(
        side_effect=httpx.ConnectTimeout("timed out")
    )

    provider = GeminiProvider(
        api_key="test-key",
        base_url=BASE,
    )

    try:
        with pytest.raises(ProviderError) as exc:
            await provider.chat(make_req())

        assert exc.value.status_code == 504
        assert exc.value.retryable is True

    finally:
        await provider.aclose()


# ---------- Malformed completion response regression ----------

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        pytest.param(
            None,
            id="null-response",
        ),
        pytest.param(
            [],
            id="list-response",
        ),
        pytest.param(
            "invalid",
            id="string-response",
        ),
        pytest.param(
            42,
            id="numeric-response",
        ),
        pytest.param(
            {"candidates": None},
            id="null-candidates",
        ),
        pytest.param(
            {"candidates": {}},
            id="dictionary-candidates",
        ),
        pytest.param(
            {"candidates": [None]},
            id="null-candidate",
        ),
        pytest.param(
            {"candidates": ["invalid"]},
            id="string-candidate",
        ),
        pytest.param(
            {"candidates": [{"content": None}]},
            id="null-content",
        ),
        pytest.param(
            {"candidates": [{"content": []}]},
            id="list-content",
        ),
        pytest.param(
            {
                "candidates": [
                    {"content": {"parts": None}}
                ]
            },
            id="null-parts",
        ),
        pytest.param(
            {
                "candidates": [
                    {"content": {"parts": {}}}
                ]
            },
            id="dictionary-parts",
        ),
        pytest.param(
            {
                "candidates": [
                    {"content": {"parts": [None]}}
                ]
            },
            id="null-part",
        ),
        pytest.param(
            {
                "candidates": [
                    {"content": {"parts": ["invalid"]}}
                ]
            },
            id="string-part",
        ),
        pytest.param(
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": 123}]
                        }
                    }
                ]
            },
            id="numeric-text",
        ),
        pytest.param(
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": None}]
                        }
                    }
                ]
            },
            id="null-text",
        ),
        pytest.param(
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": "hello",
                                    "thought": "invalid",
                                }
                            ]
                        }
                    }
                ]
            },
            id="invalid-thought",
        ),
        pytest.param(
            {"candidates": [{"finishReason": []}]},
            id="invalid-finish-reason",
        ),
        pytest.param(
            {"promptFeedback": []},
            id="invalid-prompt-feedback",
        ),
        pytest.param(
            {
                "promptFeedback": {
                    "blockReason": {}
                }
            },
            id="invalid-block-reason",
        ),
        pytest.param(
            {
                **OK_BODY,
                "usageMetadata": [],
            },
            id="invalid-usage-metadata",
        ),
        pytest.param(
            {
                **OK_BODY,
                "usageMetadata": None,
            },
            id="null-usage-metadata",
        ),
        pytest.param(
            {
                **OK_BODY,
                "usageMetadata": {
                    "promptTokenCount": [],
                    "totalTokenCount": 10,
                },
            },
            id="invalid-prompt-count",
        ),
        pytest.param(
            {
                **OK_BODY,
                "usageMetadata": {
                    "promptTokenCount": 5,
                    "totalTokenCount": "invalid",
                },
            },
            id="invalid-total-count",
        ),
        pytest.param(
            {
                **OK_BODY,
                "usageMetadata": {
                    "promptTokenCount": 5,
                    "totalTokenCount": 4,
                },
            },
            id="total-tokens-less-than-prompt-tokens",
        ),
    ],
)
@respx.mock
async def test_malformed_completion_response_is_normalized(body):
    route = respx.post(URL).mock(
        return_value=httpx.Response(
            200,
            content=json.dumps(body),
            headers={
                "Content-Type": "application/json",
            },
        )
    )

    provider = GeminiProvider(
        api_key="test-key",
        base_url=BASE,
    )

    try:
        with pytest.raises(ProviderError) as exc:
            await provider.chat(make_req())

        assert exc.value.status_code == 502
        assert exc.value.code == "provider_error"
        assert exc.value.provider == "gemini"
        assert exc.value.retryable is False
        assert route.call_count == 1

    finally:
        await provider.aclose()


# ---------- Empty response compatibility ----------

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        pytest.param({}, id="missing-candidates"),
        pytest.param(
            {"candidates": []},
            id="empty-candidates",
        ),
    ],
)
@respx.mock
async def test_empty_candidates_preserve_empty_response_error(body):
    respx.post(URL).mock(
        return_value=httpx.Response(
            200,
            json=body,
        )
    )

    provider = GeminiProvider(
        api_key="test-key",
        base_url=BASE,
    )

    try:
        with pytest.raises(ProviderError) as exc:
            await provider.chat(make_req())

        assert exc.value.status_code == 502
        assert exc.value.code == "empty_response"
        assert exc.value.retryable is False

    finally:
        await provider.aclose()


# ---------- Finish-only candidate compatibility ----------

@pytest.mark.asyncio
@respx.mock
async def test_finish_only_candidate_is_accepted():
    body = {
        "candidates": [
            {
                "finishReason": "STOP",
            }
        ]
    }

    respx.post(URL).mock(
        return_value=httpx.Response(
            200,
            json=body,
        )
    )

    provider = GeminiProvider(
        api_key="test-key",
        base_url=BASE,
    )

    try:
        result = await provider.chat(make_req())

        assert result.choices[0].message.content == ""
        assert result.choices[0].finish_reason == "stop"

    finally:
        await provider.aclose()


# ---------- Thought filtering and cached usage compatibility ----------

@pytest.mark.asyncio
@respx.mock
async def test_valid_parts_and_cached_usage_are_preserved():
    body = {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [
                        {
                            "text": "Internal thought",
                            "thought": True,
                        },
                        {
                            "inlineData": {
                                "mimeType": "image/png",
                                "data": "AA==",
                            }
                        },
                        {
                            "text": "Hello ",
                        },
                        {
                            "text": "world!",
                        },
                    ],
                },
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 100,
            "cachedContentTokenCount": 40,
            "candidatesTokenCount": 10,
            "thoughtsTokenCount": 10,
            "totalTokenCount": 120,
        },
    }

    respx.post(URL).mock(
        return_value=httpx.Response(
            200,
            json=body,
        )
    )

    provider = GeminiProvider(
        api_key="test-key",
        base_url=BASE,
    )

    try:
        result = await provider.chat(make_req())

        assert (
            result.choices[0].message.content
            == "Hello world!"
        )

        assert result.choices[0].finish_reason == "stop"

        assert result.usage.prompt_tokens == 100
        assert result.usage.completion_tokens == 20
        assert result.usage.total_tokens == 120

        assert result.usage.prompt_tokens_details is not None

        assert (
            result.usage.prompt_tokens_details.cached_tokens
            == 40
        )

    finally:
        await provider.aclose()

@pytest.mark.asyncio
@respx.mock
async def test_equal_prompt_and_total_tokens_are_accepted():
    body = {
        **OK_BODY,
        "usageMetadata": {
            "promptTokenCount": 5,
            "candidatesTokenCount": 0,
            "totalTokenCount": 5,
        },
    }

    respx.post(URL).mock(
        return_value=httpx.Response(200, json=body)
    )

    provider = GeminiProvider(
        api_key="test-key",
        base_url=BASE,
    )

    try:
        result = await provider.chat(make_req())

        assert result.usage.prompt_tokens == 5
        assert result.usage.completion_tokens == 0
        assert result.usage.total_tokens == 5

    finally:
        await provider.aclose()