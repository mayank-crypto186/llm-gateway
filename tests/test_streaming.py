
import json
import asyncio
import httpx
import pytest
import respx

from app.config import settings
from app.provider_health import HealthTracker
from app.providers.base import ProviderError
from app.providers.gemini import GeminiProvider
from app.providers.groq import GroqProvider
from app.schemas import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatMessage,
    DeltaMessage,
    StreamChoice,
)
from app.streaming import sse_stream, stream_response
from app.router import Target

GROQ_BASE = "https://api.groq.com/openai/v1"
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_PATH = "/v1beta/models/gemini-test:streamGenerateContent"
SSE_HEADERS = {"content-type": "text/event-stream"}


# ---------- helpers ----------
def req_for(model: str, **kwargs) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model=model,
        messages=[ChatMessage(role="user", content="hi")],
        stream=True,
        **kwargs,
    )


def sse_body(*events: str) -> bytes:
    return "".join(f"data: {e}\n\n" for e in events).encode()


def groq_event(content=None, finish=None) -> str:
    delta = {} if content is None else {"content": content}
    return json.dumps(
        {
            "id": "c1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "llama-test",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
    )


def gemini_event(text=None, finish=None) -> str:
    cand = {}
    if text is not None:
        cand["content"] = {"role": "model", "parts": [{"text": text}]}
    if finish:
        cand["finishReason"] = finish
    return json.dumps({"candidates": [cand]})


async def collect(agen):
    return [c async for c in agen]


def text_of(chunks) -> str:
    return "".join(c.choices[0].delta.content or "" for c in chunks)


def mk(content: str) -> ChatCompletionChunk:
    return ChatCompletionChunk(
        id="c",
        created=1,
        model="m",
        choices=[StreamChoice(delta=DeltaMessage(content=content))],
    )


# ---------- Groq ----------
@pytest.mark.asyncio
@respx.mock
async def test_groq_stream_success():
    body = sse_body(
        groq_event("Hel"), groq_event("lo"), groq_event(None, "stop"), "[DONE]"
    )
    respx.post(f"{GROQ_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, content=body, headers=SSE_HEADERS)
    )
    provider = GroqProvider(api_key="k", base_url=GROQ_BASE)
    chunks = await collect(provider.stream(req_for("llama-test")))
    assert text_of(chunks) == "Hello"
    assert chunks[-1].choices[0].finish_reason == "stop"
    await provider.aclose()


@pytest.mark.asyncio
@respx.mock
async def test_groq_error_before_stream_is_raised_on_first_chunk():
    respx.post(f"{GROQ_BASE}/chat/completions").mock(
        return_value=httpx.Response(429, json={"error": {"message": "slow down"}})
    )
    provider = GroqProvider(api_key="k", base_url=GROQ_BASE)
    with pytest.raises(ProviderError) as exc:
        await provider.stream(req_for("llama-test")).__anext__()
    assert exc.value.status_code == 429
    assert exc.value.retryable is True
    await provider.aclose()


@pytest.mark.asyncio
@respx.mock
async def test_groq_stream_without_done_is_truncated():
    body = sse_body(groq_event("Hel"))
    respx.post(f"{GROQ_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, content=body, headers=SSE_HEADERS)
    )
    provider = GroqProvider(api_key="k", base_url=GROQ_BASE)
    with pytest.raises(ProviderError) as exc:
        await collect(provider.stream(req_for("llama-test")))
    assert exc.value.code == "stream_truncated"
    await provider.aclose()


@pytest.mark.asyncio
async def test_groq_stream_missing_key(monkeypatch):
    monkeypatch.setattr(settings, "groq_api_key", "")
    provider = GroqProvider(base_url=GROQ_BASE)
    with pytest.raises(ProviderError) as exc:
        await provider.stream(req_for("llama-test")).__anext__()
    assert exc.value.code == "missing_api_key"
    await provider.aclose()


# ---------- Gemini ----------
@pytest.mark.asyncio
@respx.mock
async def test_gemini_stream_success_translates_chunks():
    body = sse_body(gemini_event("Hel"), gemini_event("lo", "STOP"))
    respx.route(method="POST", path=GEMINI_PATH).mock(
        return_value=httpx.Response(200, content=body, headers=SSE_HEADERS)
    )
    provider = GeminiProvider(api_key="k", base_url=GEMINI_BASE)
    chunks = await collect(provider.stream(req_for("gemini-test")))
    assert chunks[0].choices[0].delta.role == "assistant"
    assert text_of(chunks) == "Hello"
    assert chunks[-1].choices[0].finish_reason == "stop"
    await provider.aclose()


@pytest.mark.asyncio
@respx.mock
async def test_gemini_stream_without_finish_reason_is_truncated():
    body = sse_body(gemini_event("Hel"))
    respx.route(method="POST", path=GEMINI_PATH).mock(
        return_value=httpx.Response(200, content=body, headers=SSE_HEADERS)
    )
    provider = GeminiProvider(api_key="k", base_url=GEMINI_BASE)
    with pytest.raises(ProviderError) as exc:
        await collect(provider.stream(req_for("gemini-test")))
    assert exc.value.code == "stream_truncated"
    await provider.aclose()


@pytest.mark.asyncio
@respx.mock
async def test_gemini_blocked_prompt_fails_before_first_chunk():
    body = sse_body(json.dumps({"promptFeedback": {"blockReason": "SAFETY"}}))
    respx.route(method="POST", path=GEMINI_PATH).mock(
        return_value=httpx.Response(200, content=body, headers=SSE_HEADERS)
    )
    provider = GeminiProvider(api_key="k", base_url=GEMINI_BASE)
    with pytest.raises(ProviderError) as exc:
        await provider.stream(req_for("gemini-test")).__anext__()
    assert exc.value.code == "content_blocked"
    assert exc.value.status_code == 400
    await provider.aclose()


@pytest.mark.asyncio
@respx.mock
async def test_gemini_stream_rejects_tool_message_before_any_request():
    route = respx.route(method="POST", path=GEMINI_PATH).mock(
        return_value=httpx.Response(200, content=b"", headers=SSE_HEADERS)
    )
    req = ChatCompletionRequest(
        model="gemini-test",
        messages=[ChatMessage(role="tool", content="x")],
        stream=True,
    )
    provider = GeminiProvider(api_key="k", base_url=GEMINI_BASE)
    with pytest.raises(ProviderError) as exc:
        await provider.stream(req).__anext__()
    assert exc.value.code == "unsupported_message_role"
    assert not route.called
    await provider.aclose()


# ---------- SSE formatting and cleanup ----------
@pytest.mark.asyncio
async def test_sse_stream_formats_events_and_ends_with_done():
    async def rest():
        yield mk("b")

    out = [e async for e in sse_stream(mk("a"), rest())]
    assert len(out) == 3
    assert out[0].startswith("data: ") and out[0].endswith("\n\n")
    assert json.loads(out[0][6:])["choices"][0]["delta"]["content"] == "a"
    assert out[-1] == "data: [DONE]\n\n"


@pytest.mark.asyncio
async def test_sse_stream_reports_mid_stream_error_without_done():
    async def rest():
        yield mk("b")
        raise ProviderError(502, "stream_truncated", "cut", False)

    out = [e async for e in sse_stream(mk("a"), rest())]
    assert "[DONE]" not in "".join(out)
    err = json.loads(out[-1][6:])
    assert err["error"]["code"] == "stream_truncated"


@pytest.mark.asyncio
async def test_sse_stream_closes_upstream_when_consumer_stops_early():
    closed = False

    async def upstream():
        nonlocal closed
        try:
            for i in range(10):
                yield mk(str(i))
        finally:
            closed = True

    agen = upstream()
    first = await agen.__anext__()
    stream = sse_stream(first, agen)
    await stream.__anext__()
    await stream.__anext__()
    await stream.aclose()
    assert closed


# ---------- Health tracking and cancellation ----------
@pytest.mark.asyncio
async def test_stream_cancellation_does_not_affect_provider_health():
    health = HealthTracker()
    closed = False

    class FakeProvider:
        name = "fake"

        async def stream(self, req):
            nonlocal closed
            try:
                yield mk("first")
                await asyncio.Event().wait()
            finally:
                closed = True

    providers = {"groq": FakeProvider()}
    targets = [Target("groq", "test-model")]

    response = await stream_response(
        providers,
        targets,
        req_for("test-model"),
        health,
    )

    stream = response.body_iterator
    await stream.__anext__()
    await stream.aclose()

    stats = health.snapshot()

    assert closed is True
    assert stats["data"] == []
    assert stats["overall"] == "unknown"


# ---------- Streaming fallback ----------
@pytest.mark.asyncio
@respx.mock
async def test_empty_stream_falls_back_to_next_provider():
    groq_route = respx.post(
        f"{GROQ_BASE}/chat/completions"
    ).mock(
        return_value=httpx.Response(
            200,
            content=sse_body("[DONE]"),
            headers=SSE_HEADERS,
        )
    )

    gemini_route = respx.route(
        method="POST",
        path=GEMINI_PATH,
    ).mock(
        return_value=httpx.Response(
            200,
            content=sse_body(
                gemini_event("Recovered", "STOP")
            ),
            headers=SSE_HEADERS,
        )
    )

    groq = GroqProvider(api_key="k", base_url=GROQ_BASE)
    gemini = GeminiProvider(api_key="k", base_url=GEMINI_BASE)

    providers = {
        "groq": groq,
        "gemini": gemini,
    }

    targets = [
        Target("groq", "llama-test"),
        Target("gemini", "gemini-test"),
    ]

    try:
        response = await stream_response(
            providers,
            targets,
            req_for("chain"),
            HealthTracker(),
        )

        events = [
            event async for event in response.body_iterator
        ]

        assert response.headers["x-gateway-provider"] == "gemini"
        assert response.headers["x-gateway-model"] == "gemini-test"
        assert response.headers["x-gateway-fallbacks"] == "1"

        assert "Recovered" in "".join(events)
        assert events[-1] == "data: [DONE]\n\n"

        assert groq_route.call_count == 1
        assert gemini_route.call_count == 1

    finally:
        await groq.aclose()
        await gemini.aclose()
