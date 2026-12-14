import asyncio
from contextlib import asynccontextmanager

import httpx
import pytest
import respx

from app.config import settings
from app.providers.base import (
    ProviderError,
    error_from_httpx,
    error_from_status,
    iter_response_lines,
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


def test_upstream_404_does_not_count_against_provider():
    err = error_from_status("groq", 404, "not found")

    assert err.upstream_status == 404
    assert err.retryable is False
    assert err.counts_against_provider is False


@pytest.mark.parametrize(
    "error, expected",
    [
        (ProviderError(502, "provider_error", "x", True), True),
        (ProviderError(429, "provider_rate_limited", "x", True), True),
        (ProviderError(504, "provider_timeout", "x", True), True),
        (ProviderError(502, "provider_unreachable", "x", True), True),
        (ProviderError(502, "provider_error", "x", True, "p", 404), False),
        (ProviderError(502, "provider_auth_error", "x", False), True),
        (ProviderError(502, "stream_truncated", "x", False), True),
        (ProviderError(502, "empty_response", "x", False), True),
        (ProviderError(502, "invalid_stream_data", "x", False), True),
        (ProviderError(400, "provider_bad_request", "x", False, "p", 400), False),
        (ProviderError(404, "provider_bad_request", "x", False, "p", 404), False),
        (ProviderError(500, "missing_api_key", "x", False), False),
        (ProviderError(400, "content_blocked", "x", False), False),
        (ProviderError(400, "unsupported_content", "x", False), False),
        (ProviderError(503, "provider_circuit_open", "x", False), False),
    ],
)
def test_counts_against_provider(error, expected):
    assert error.counts_against_provider is expected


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
    
GEMINI_STREAM_PATH = "/v1beta/models/gemini-test:streamGenerateContent"
SSE_HEADERS = {"content-type": "text/event-stream"}

GROQ_STREAM_BODY = (
    'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m",'
    '"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":"stop"}]}\n\n'
    "data: [DONE]\n\n"
).encode()

GEMINI_STREAM_BODY = (
    'data: {"candidates":[{"content":{"role":"model","parts":[{"text":"hi"}]},'
    '"finishReason":"STOP"}]}\n\n'
).encode()


class TrackedBytesIterator:
    def __init__(self, stream):
        self.stream = stream
        self.chunks = iter(stream.chunks)
        self.waiting = asyncio.Event()
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self.chunks)
        except StopIteration:
            if self.stream.block_after_chunks:
                self.waiting.set()
                await asyncio.Future()
            raise StopAsyncIteration

    async def aclose(self):
        self.closed = True


class TrackedByteStream(httpx.AsyncByteStream):
    def __init__(self, chunks, *, block_after_chunks=False):
        self.chunks = chunks
        self.block_after_chunks = block_after_chunks
        self.iterators = []
        self.closed = False

    def __aiter__(self):
        iterator = TrackedBytesIterator(self)
        self.iterators.append(iterator)
        return iterator

    async def aclose(self):
        self.closed = True


class FakeStreamingClient:
    def __init__(self, byte_stream):
        self.byte_stream = byte_stream

    @asynccontextmanager
    async def stream(self, *_args, **_kwargs):
        response = httpx.Response(
            200,
            stream=self.byte_stream,
            headers=SSE_HEADERS,
            request=httpx.Request("POST", "https://provider.test/stream"),
        )
        try:
            yield response
        finally:
            await response.aclose()

    async def aclose(self):
        await self.byte_stream.aclose()


def provider_stream_route(provider_name, body, *, block_after_chunks=False):
    byte_stream = TrackedByteStream(
        [body], block_after_chunks=block_after_chunks
    )
    if provider_name == "groq":
        return (
            GroqProvider(
                api_key="k",
                base_url=GROQ_BASE,
                client=FakeStreamingClient(byte_stream),
            ),
            "llama-test",
            byte_stream,
        )
    return (
        GeminiProvider(
            api_key="k",
            base_url=GEMINI_BASE,
            client=FakeStreamingClient(byte_stream),
        ),
        "gemini-test",
        byte_stream,
    )


@pytest.mark.asyncio
async def test_iter_response_lines_decodes_split_utf8_crlf_and_final_line():
    byte_stream = TrackedByteStream([b"caf\xc3", b"\xa9\r", b"\nlast"])
    response = httpx.Response(
        200,
        stream=byte_stream,
        headers=SSE_HEADERS,
        request=httpx.Request("POST", "https://provider.test/stream"),
    )

    lines = [line async for line in iter_response_lines(response)]

    assert lines == ["caf\u00e9", "last"]
    assert byte_stream.iterators[0].closed
    await response.aclose()


def stream_req(model: str) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model=model,
        messages=[ChatMessage(role="user", content="hi")],
        stream=True,
    )


@pytest.mark.asyncio
@respx.mock
async def test_groq_stream_uses_stream_read_timeout(monkeypatch):
    monkeypatch.setattr(settings, "provider_read_timeout", 11.0)
    monkeypatch.setattr(settings, "provider_stream_read_timeout", 7.0)
    route = respx.post(f"{GROQ_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, content=GROQ_STREAM_BODY, headers=SSE_HEADERS)
    )
    provider = GroqProvider(api_key="k", base_url=GROQ_BASE)
    _ = [c async for c in provider.stream(stream_req("llama-test"))]
    timeout = route.calls.last.request.extensions["timeout"]
    assert timeout["read"] == 7.0  # the streaming value, not the 11.0 default
    await provider.aclose()


@pytest.mark.asyncio
async def test_groq_stream_closes_iterator_after_done():
    provider, model, byte_stream = provider_stream_route(
        "groq", GROQ_STREAM_BODY
    )

    chunks = [chunk async for chunk in provider.stream(stream_req(model))]

    assert chunks
    assert byte_stream.iterators[0].closed
    assert byte_stream.closed
    await provider.aclose()


@pytest.mark.parametrize("provider_name", ["groq", "gemini"])
@pytest.mark.asyncio
async def test_provider_stream_closes_iterator_on_early_error(
    provider_name,
):
    provider, model, byte_stream = provider_stream_route(
        provider_name, b"data: not-json\n\n"
    )

    with pytest.raises(ProviderError) as exc:
        await provider.stream(stream_req(model)).__anext__()

    assert exc.value.code == "invalid_stream_data"
    assert byte_stream.iterators[0].closed
    assert byte_stream.closed
    await provider.aclose()


@pytest.mark.parametrize("provider_name", ["groq", "gemini"])
@pytest.mark.asyncio
async def test_provider_stream_closes_iterator_on_cancellation(
    provider_name,
):
    first_line = (
        'data: {"id":"c1","object":"chat.completion.chunk",'
        '"created":1,"model":"m","choices":[{"index":0,'
        '"delta":{"content":"hi"},"finish_reason":"stop"}]}'
        if provider_name == "groq"
        else 'data: {"candidates":[{"content":{"parts":[]},'
             '"finishReason":"STOP"}]}'
    )
    provider, model, byte_stream = provider_stream_route(
        provider_name,
        (first_line + "\n\n").encode(),
        block_after_chunks=True,
    )
    stream = provider.stream(stream_req(model))

    # Gemini yields its role and finish chunks from the first SSE event.
    await stream.__anext__()
    if provider_name == "gemini":
        await stream.__anext__()

    pending = asyncio.create_task(stream.__anext__())
    await asyncio.wait_for(
        byte_stream.iterators[0].waiting.wait(), timeout=1.0
    )
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending

    assert byte_stream.iterators[0].closed
    assert byte_stream.closed
    await provider.aclose()


@pytest.mark.asyncio
@respx.mock
async def test_gemini_stream_uses_stream_read_timeout(monkeypatch):
    monkeypatch.setattr(settings, "provider_read_timeout", 11.0)
    monkeypatch.setattr(settings, "provider_stream_read_timeout", 7.0)
    route = respx.route(method="POST", path=GEMINI_STREAM_PATH).mock(
        return_value=httpx.Response(
            200, content=GEMINI_STREAM_BODY, headers=SSE_HEADERS
        )
    )
    provider = GeminiProvider(api_key="k", base_url=GEMINI_BASE)
    _ = [c async for c in provider.stream(stream_req("gemini-test"))]
    timeout = route.calls.last.request.extensions["timeout"]
    assert timeout["read"] == 7.0
    await provider.aclose()


@pytest.mark.asyncio
@respx.mock
async def test_non_streaming_requests_keep_the_regular_read_timeout(monkeypatch):
    # Contrast check: only streaming gets the stream-specific value.
    monkeypatch.setattr(settings, "provider_read_timeout", 11.0)
    monkeypatch.setattr(settings, "provider_stream_read_timeout", 7.0)
    route = respx.post(GEMINI_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [{"text": "hi"}]},
                        "finishReason": "STOP",
                    }
                ]
            },
        )
    )
    provider = GeminiProvider(api_key="k", base_url=GEMINI_BASE)  # built after patch
    await provider.chat(req_for("gemini-test"))
    assert route.calls.last.request.extensions["timeout"]["read"] == 11.0
    await provider.aclose()


@pytest.mark.asyncio
@respx.mock
async def test_stream_read_timeout_before_first_chunk_raises_normalized_error():
    respx.post(f"{GROQ_BASE}/chat/completions").mock(
        side_effect=httpx.ReadTimeout("slow")
    )
    respx.route(method="POST", path=GEMINI_STREAM_PATH).mock(
        side_effect=httpx.ReadTimeout("slow")
    )
    groq = GroqProvider(api_key="k", base_url=GROQ_BASE)
    gemini = GeminiProvider(api_key="k", base_url=GEMINI_BASE)
    for provider, model in ((groq, "llama-test"), (gemini, "gemini-test")):
        with pytest.raises(ProviderError) as exc:
            await provider.stream(stream_req(model)).__anext__()
        assert exc.value.status_code == 504
        assert exc.value.code == "provider_timeout"
        assert exc.value.provider == provider.name
        assert exc.value.retryable is True
    await groq.aclose()
    await gemini.aclose()
