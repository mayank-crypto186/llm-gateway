import json
import logging

import httpx
import pytest
import respx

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
from app.streaming import sse_stream

GROQ_BASE = "https://api.groq.com/openai/v1"
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_STREAM_PATH = "/v1beta/models/gemini-test:streamGenerateContent"
SSE_HEADERS = {"content-type": "text/event-stream"}


# ---------- helpers ----------
def stream_req(model: str) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model=model,
        messages=[ChatMessage(role="user", content="hi")],
        stream=True,
    )


def chunk(text: str) -> ChatCompletionChunk:
    return ChatCompletionChunk(
        id="c",
        created=1,
        model="m",
        choices=[StreamChoice(delta=DeltaMessage(content=text))],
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


def stream_then_fail(first: bytes, error: Exception):
    """A response body that sends `first`, then fails the way a broken connection would."""

    async def body():
        yield first
        raise error

    return body()


def upstream(items, error=None):
    """An async generator of chunks that can fail at the end. Returns (generator, state)."""
    state = {"closed": False}

    async def gen():
        try:
            for item in items:
                yield item
            if error is not None:
                raise error
        finally:
            state["closed"] = True

    return gen(), state


def text_of(chunks) -> str:
    return "".join(c.choices[0].delta.content or "" for c in chunks)


def event_body(event: str) -> dict:
    return json.loads(event[len("data: "):])


@pytest.fixture
def stream_logs():
    """Capture the streaming logger's messages (independent of uvicorn's log config)."""
    logger = logging.getLogger("uvicorn.error")
    messages: list[str] = []

    class Capture(logging.Handler):
        def emit(self, record):
            messages.append(record.getMessage())

    handler = Capture(level=logging.INFO)
    previous_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    yield messages
    logger.removeHandler(handler)
    logger.setLevel(previous_level)


# ---------- what the client sees (sse_stream) ----------
@pytest.mark.asyncio
async def test_successful_stream_ends_with_done(stream_logs):
    rest, state = upstream([chunk("b"), chunk("c")])
    events = [e async for e in sse_stream(chunk("a"), rest)]
    assert len(events) == 4  # three chunks and [DONE]
    assert events[-1] == "data: [DONE]\n\n"
    assert state["closed"]
    assert "SSE stream closed (completed=True, outcome=completed, chunks=3)" in stream_logs


@pytest.mark.asyncio
async def test_provider_failure_mid_stream_is_reported_without_done(stream_logs):
    error = ProviderError(504, "provider_timeout", "stalled", True, "gemini")
    rest, state = upstream([chunk("b")], error)
    events = [e async for e in sse_stream(chunk("a"), rest)]
    assert len(events) == 3  # two chunks and the error event
    assert not any("[DONE]" in e for e in events)
    body = event_body(events[-1])["error"]
    assert (body["code"], body["type"], body["provider"]) == (
        "provider_timeout",
        "timeout_error",
        "gemini",
    )
    assert state["closed"]
    assert "stream_failed provider=gemini code=provider_timeout chunks=2" in stream_logs
    assert "SSE stream closed (completed=False, outcome=error, chunks=2)" in stream_logs


@pytest.mark.asyncio
async def test_unexpected_error_mid_stream_gets_a_generic_error_event(stream_logs):
    rest, state = upstream([chunk("b")], RuntimeError("secret detail: db password"))
    events = [e async for e in sse_stream(chunk("a"), rest)]
    assert len(events) == 3
    assert not any("[DONE]" in e for e in events)
    body = event_body(events[-1])["error"]
    assert body["code"] == "stream_internal_error"
    assert body["type"] == "api_error"
    assert "secret" not in events[-1]  # internal details are not sent to the client
    assert state["closed"]
    assert any(
        "stream_failed" in m and "code=stream_internal_error" in m for m in stream_logs
    )


@pytest.mark.asyncio
async def test_client_disconnect_is_not_an_error(stream_logs):
    rest, state = upstream([chunk(str(i)) for i in range(10)])
    stream = sse_stream(chunk("a"), rest)
    await stream.__anext__()
    await stream.__anext__()
    await stream.aclose()  # what a client disconnect triggers
    assert state["closed"]  # the provider stream is closed, so no more tokens are paid for
    closed = [m for m in stream_logs if m.startswith("SSE stream closed")]
    assert closed == ["SSE stream closed (completed=False, outcome=disconnected, chunks=2)"]
    assert not any("stream_failed" in m for m in stream_logs)


# ---------- provider stream fails after the first chunk ----------
FAILURES = [
    (httpx.ReadTimeout, "provider_timeout", 504),
    (httpx.RemoteProtocolError, "provider_unreachable", 502),
]


@pytest.mark.parametrize("error_cls, code, status", FAILURES)
@pytest.mark.asyncio
@respx.mock
async def test_groq_failure_after_the_first_chunk_is_normalized(error_cls, code, status):
    body = stream_then_fail(sse_body(groq_event("Hel")), error_cls("mid-stream failure"))
    respx.post(f"{GROQ_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, content=body, headers=SSE_HEADERS)
    )
    provider = GroqProvider(api_key="k", base_url=GROQ_BASE)
    received = []
    with pytest.raises(ProviderError) as exc:
        async for c in provider.stream(stream_req("llama-test")):
            received.append(c)
    assert text_of(received) == "Hel"  # what arrived before the failure
    assert (exc.value.code, exc.value.status_code) == (code, status)
    assert exc.value.provider == "groq"
    await provider.aclose()


@pytest.mark.parametrize("error_cls, code, status", FAILURES)
@pytest.mark.asyncio
@respx.mock
async def test_gemini_failure_after_the_first_chunk_is_normalized(error_cls, code, status):
    body = stream_then_fail(sse_body(gemini_event("Hel")), error_cls("mid-stream failure"))
    respx.route(method="POST", path=GEMINI_STREAM_PATH).mock(
        return_value=httpx.Response(200, content=body, headers=SSE_HEADERS)
    )
    provider = GeminiProvider(api_key="k", base_url=GEMINI_BASE)
    received = []
    with pytest.raises(ProviderError) as exc:
        async for c in provider.stream(stream_req("gemini-test")):
            received.append(c)
    assert text_of(received) == "Hel"
    assert (exc.value.code, exc.value.status_code) == (code, status)
    assert exc.value.provider == "gemini"
    await provider.aclose()


@pytest.mark.asyncio
@respx.mock
async def test_groq_garbled_data_after_the_first_chunk():
    body = sse_body(groq_event("Hel")) + b"data: {not json\n\n"
    respx.post(f"{GROQ_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, content=body, headers=SSE_HEADERS)
    )
    provider = GroqProvider(api_key="k", base_url=GROQ_BASE)
    received = []
    with pytest.raises(ProviderError) as exc:
        async for c in provider.stream(stream_req("llama-test")):
            received.append(c)
    assert text_of(received) == "Hel"
    assert exc.value.code == "invalid_stream_data"
    assert exc.value.retryable is False
    await provider.aclose()


@pytest.mark.asyncio
@respx.mock
async def test_gemini_garbled_data_after_the_first_chunk():
    body = sse_body(gemini_event("Hel")) + b"data: {not json\n\n"
    respx.route(method="POST", path=GEMINI_STREAM_PATH).mock(
        return_value=httpx.Response(200, content=body, headers=SSE_HEADERS)
    )
    provider = GeminiProvider(api_key="k", base_url=GEMINI_BASE)
    received = []
    with pytest.raises(ProviderError) as exc:
        async for c in provider.stream(stream_req("gemini-test")):
            received.append(c)
    assert text_of(received) == "Hel"
    assert exc.value.code == "invalid_stream_data"
    assert exc.value.retryable is False
    await provider.aclose()
