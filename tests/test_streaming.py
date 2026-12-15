
import json
import asyncio
import time
import httpx
import pytest
import respx
import anyio
from starlette.requests import ClientDisconnect
from app.config import settings
from app.breaker import BreakerConfig, InMemoryBreakerStore, State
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


# ---------- Circuit breaker streaming lifecycle ----------
def configure_stream_breaker(
    monkeypatch, *, threshold=5, cooldown=30.0, probe_lease=10.0
):
    monkeypatch.setattr(settings, "breaker_enabled", True)
    monkeypatch.setattr(settings, "breaker_failure_threshold", threshold)
    monkeypatch.setattr(settings, "breaker_cooldown_seconds", cooldown)
    monkeypatch.setattr(settings, "breaker_probe_lease_seconds", probe_lease)
    return BreakerConfig.from_settings()


async def open_stream_breaker(store, cfg, provider, *, opened_at):
    for offset in range(cfg.failure_threshold):
        await store.record_failure(provider, cfg, opened_at + offset, None)


class RecordingBreakerStore:
    def __init__(self, inner):
        self.inner = inner
        self.events = []

    async def acquire(self, provider, cfg, now):
        self.events.append("acquire")
        return await self.inner.acquire(provider, cfg, now)

    async def record_success(self, provider, cfg, now, probe_id):
        self.events.append(("success", probe_id))
        return await self.inner.record_success(provider, cfg, now, probe_id)

    async def record_failure(self, provider, cfg, now, probe_id):
        self.events.append(("failure", probe_id))
        return await self.inner.record_failure(provider, cfg, now, probe_id)

    async def release(self, provider, probe_id):
        self.events.append(("release", probe_id))
        return await self.inner.release(provider, probe_id)

    async def snapshot(self, provider, cfg, now):
        return await self.inner.snapshot(provider, cfg, now)


@pytest.mark.asyncio
async def test_stream_acquires_before_first_chunk_and_records_success_on_completion(
    monkeypatch,
):
    cfg = configure_stream_breaker(monkeypatch, threshold=1, cooldown=0.01)
    store = InMemoryBreakerStore()
    await open_stream_breaker(
        store, cfg, "groq", opened_at=time.time() - 5
    )
    events = []

    class FakeProvider:
        async def stream(self, _req):
            state = store._states["groq"]
            assert state.state is State.HALF_OPEN
            assert state.probe_id is not None
            events.append("provider_started")
            yield mk("first")
            events.append("provider_continued")
            yield mk("last")

    response = await stream_response(
        {"groq": FakeProvider()},
        [Target("groq", "test-model")],
        req_for("test-model"),
        HealthTracker(),
        breaker_store=store,
    )

    body = response.body_iterator
    assert "first" in await body.__anext__()
    state = store._states["groq"]
    assert state.state is State.HALF_OPEN
    assert state.probe_id is not None
    assert events == ["provider_started"]

    assert "last" in await body.__anext__()
    assert store._states["groq"].state is State.HALF_OPEN
    assert "[DONE]" in await body.__anext__()
    assert store._states["groq"].state is State.CLOSED
    assert events == ["provider_started", "provider_continued"]
    with pytest.raises(StopAsyncIteration):
        await body.__anext__()


@pytest.mark.asyncio
async def test_expired_stream_probe_cannot_change_replacement_probe(monkeypatch):
    cfg = configure_stream_breaker(
        monkeypatch,
        threshold=1,
        cooldown=0.01,
        probe_lease=0.05,
    )
    store = InMemoryBreakerStore()
    await open_stream_breaker(
        store, cfg, "groq", opened_at=time.time() - 5
    )
    resume = asyncio.Event()
    finished = False

    class SlowProvider:
        async def stream(self, _req):
            nonlocal finished
            try:
                yield mk("first")
                await resume.wait()
                yield mk("last")
            finally:
                finished = True

    response = await stream_response(
        {"groq": SlowProvider()},
        [Target("groq", "test-model")],
        req_for("test-model"),
        HealthTracker(),
        breaker_store=store,
    )
    body = response.body_iterator
    assert "first" in await body.__anext__()
    original_probe_id = store._states["groq"].probe_id
    assert original_probe_id is not None

    await asyncio.sleep(cfg.probe_lease_seconds + 0.03)
    replacement = await store.acquire("groq", cfg, time.time())
    assert replacement.allowed and replacement.probe
    assert replacement.probe_id is not None
    assert replacement.probe_id != original_probe_id
    assert not finished

    resume.set()
    remaining_events = [event async for event in body]

    assert any('"content":"last"' in event for event in remaining_events)
    assert remaining_events[-1] == "data: [DONE]\n\n"
    assert finished
    state = store._states["groq"]
    assert state.state is State.HALF_OPEN
    assert state.probe_id == replacement.probe_id


@pytest.mark.asyncio
async def test_each_pre_first_chunk_retry_acquires_a_fresh_permit(monkeypatch):
    configure_stream_breaker(monkeypatch)
    monkeypatch.setattr(settings, "retry_max_retries", 1)
    monkeypatch.setattr(settings, "retry_base_delay", 0.0)
    monkeypatch.setattr(settings, "retry_max_delay", 0.0)
    inner = InMemoryBreakerStore()
    store = RecordingBreakerStore(inner)
    calls = 0

    class FakeProvider:
        async def stream(self, _req):
            nonlocal calls
            calls += 1
            store.events.append("provider_started")
            if calls == 1:
                raise ProviderError(503, "provider_error", "temporary", True)
            yield mk("recovered")

    response = await stream_response(
        {"groq": FakeProvider()},
        [Target("groq", "test-model")],
        req_for("test-model"),
        HealthTracker(),
        breaker_store=store,
    )

    assert calls == 2
    assert store.events == [
        "acquire",
        "provider_started",
        ("failure", None),
        "acquire",
        "provider_started",
    ]
    await response.body_iterator.__anext__()
    await response.body_iterator.aclose()


@pytest.mark.asyncio
async def test_repeated_stream_failures_open_in_memory_breaker(monkeypatch):
    cfg = configure_stream_breaker(monkeypatch, threshold=2)
    monkeypatch.setattr(settings, "retry_max_retries", 0)
    store = InMemoryBreakerStore()
    calls = 0

    class FailingProvider:
        async def stream(self, _req):
            nonlocal calls
            calls += 1
            raise ProviderError(503, "provider_error", "temporary", True)
            yield mk("unreachable")

    for _ in range(2):
        with pytest.raises(ProviderError) as exc:
            await stream_response(
                {"groq": FailingProvider()},
                [Target("groq", "test-model")],
                req_for("test-model"),
                HealthTracker(),
                breaker_store=store,
            )
        assert exc.value.code == "provider_error"

    with pytest.raises(ProviderError) as exc:
        await stream_response(
            {"groq": FailingProvider()},
            [Target("groq", "test-model")],
            req_for("test-model"),
            HealthTracker(),
            breaker_store=store,
        )

    assert exc.value.code == "provider_circuit_open"
    assert calls == 2
    assert (await store.snapshot("groq", cfg, time.time())).state is State.OPEN


@pytest.mark.asyncio
async def test_empty_stream_counts_as_breaker_failure(monkeypatch):
    cfg = configure_stream_breaker(monkeypatch)
    store = InMemoryBreakerStore()

    class FakeProvider:
        async def stream(self, _req):
            if False:
                yield mk("unreachable")

    health = HealthTracker()
    with pytest.raises(ProviderError) as exc:
        await stream_response(
            {"groq": FakeProvider()},
            [Target("groq", "test-model")],
            req_for("test-model"),
            health,
            breaker_store=store,
        )

    assert exc.value.code == "empty_response"
    snapshot = await store.snapshot("groq", cfg, time.time())
    assert snapshot.consecutive_failures == 1
    provider_health = health.provider_status("groq")
    assert provider_health["window"]["errors"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error, expected_failures",
    [
        (ProviderError(502, "stream_truncated", "cut", False), 1),
        (
            ProviderError(
                404, "provider_bad_request", "gone", False, "groq", 404
            ),
            0,
        ),
    ],
    ids=["provider-failure", "neutral-upstream-error"],
)
async def test_mid_stream_breaker_outcome_uses_shared_failure_policy(
    monkeypatch, error, expected_failures
):
    cfg = configure_stream_breaker(monkeypatch)
    store = InMemoryBreakerStore()

    class FakeProvider:
        async def stream(self, _req):
            yield mk("first")
            raise error

    response = await stream_response(
        {"groq": FakeProvider()},
        [Target("groq", "test-model")],
        req_for("test-model"),
        HealthTracker(),
        breaker_store=store,
    )

    events = [event async for event in response.body_iterator]
    assert "[DONE]" not in "".join(events)
    assert json.loads(events[-1][6:])["error"]["code"] == error.code
    snapshot = await store.snapshot("groq", cfg, time.time())
    assert snapshot.consecutive_failures == expected_failures


@pytest.mark.asyncio
async def test_client_disconnect_closes_guarded_stream_and_releases_probe(
    monkeypatch,
):
    cfg = configure_stream_breaker(
        monkeypatch, threshold=1, cooldown=0.01
    )
    store = InMemoryBreakerStore()

    await open_stream_breaker(
        store, cfg, "groq", opened_at=time.time() - 5
    )

    closed = False
    health = HealthTracker()

    class FakeProvider:
        async def stream(self, _req):
            nonlocal closed
            try:
                yield mk("first")
                await asyncio.Event().wait()
            finally:
                closed = True

    response = await stream_response(
        {"groq": FakeProvider()},
        [Target("groq", "test-model")],
        req_for("test-model"),
        health,
        breaker_store=store,
    )

    body = response.body_iterator
    assert "first" in await body.__anext__()

    before = await store.snapshot("groq", cfg, time.time())
    probe_id = store._states["groq"].probe_id

    assert before.state is State.HALF_OPEN
    assert probe_id is not None

    await body.aclose()

    after = await store.snapshot("groq", cfg, time.time())
    state = store._states["groq"]

    assert closed is True
    assert after.state is State.HALF_OPEN
    assert after.consecutive_failures == before.consecutive_failures
    assert state.probe_id is None

    provider_health = health.provider_status("groq")
    assert provider_health["total_calls"] == 0
    assert provider_health["window"]["errors"] == 0

    replacement = await store.acquire("groq", cfg, time.time())

    assert replacement.allowed
    assert replacement.probe
    assert replacement.probe_id is not None
    assert replacement.probe_id != probe_id

    await store.release("groq", replacement.probe_id)
@pytest.mark.asyncio
async def test_cancellation_before_first_chunk_releases_probe(monkeypatch):
    cfg = configure_stream_breaker(monkeypatch, threshold=1, cooldown=0.01)
    store = InMemoryBreakerStore()
    await open_stream_breaker(
        store, cfg, "groq", opened_at=time.time() - 5
    )
    started = asyncio.Event()
    closed = False
    health = HealthTracker()

    class FakeProvider:
        async def stream(self, _req):
            nonlocal closed
            started.set()
            try:
                await asyncio.Event().wait()
                yield mk("unreachable")
            finally:
                closed = True

    task = asyncio.create_task(
        stream_response(
            {"groq": FakeProvider()},
            [Target("groq", "test-model")],
            req_for("test-model"),
            health,
            breaker_store=store,
        )
    )
    await started.wait()
    probe_id = store._states["groq"].probe_id
    assert probe_id is not None
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    state = store._states["groq"]
    assert closed is True
    assert state.state is State.HALF_OPEN
    assert state.probe_id is None
    assert health.provider_status("groq")["total_calls"] == 0


@pytest.mark.asyncio
async def test_open_circuit_does_not_enter_provider_health_tracking(monkeypatch):
    cfg = configure_stream_breaker(monkeypatch, threshold=1, cooldown=60.0)
    store = InMemoryBreakerStore()
    await open_stream_breaker(store, cfg, "groq", opened_at=time.time())
    health = HealthTracker()
    calls = []

    class FakeProvider:
        async def stream(self, _req):
            calls.append("started")
            yield mk("unexpected")

    with pytest.raises(ProviderError) as exc:
        await stream_response(
            {"groq": FakeProvider()},
            [Target("groq", "test-model")],
            req_for("test-model"),
            health,
            breaker_store=store,
        )

    assert exc.value.code == "provider_circuit_open"
    assert calls == []
    assert health.provider_status("groq")["total_calls"] == 0


@pytest.mark.asyncio
async def test_open_groq_stream_falls_back_to_healthy_gemini(monkeypatch):
    cfg = configure_stream_breaker(monkeypatch, threshold=1, cooldown=60.0)
    store = InMemoryBreakerStore()
    await open_stream_breaker(store, cfg, "groq", opened_at=time.time())
    health = HealthTracker()
    calls = {"groq": 0, "gemini": 0}

    class GroqProvider:
        async def stream(self, _req):
            calls["groq"] += 1
            yield mk("unexpected")

    class GeminiProvider:
        async def stream(self, _req):
            calls["gemini"] += 1
            yield mk("from gemini")

    response = await stream_response(
        {"groq": GroqProvider(), "gemini": GeminiProvider()},
        [Target("groq", "groq-model"), Target("gemini", "gemini-model")],
        req_for("fallback-model"),
        health,
        breaker_store=store,
    )

    events = [event async for event in response.body_iterator]

    assert calls == {"groq": 0, "gemini": 1}
    assert "from gemini" in "".join(events)
    assert events[-1] == "data: [DONE]\n\n"
    assert (await store.snapshot("groq", cfg, time.time())).state is State.OPEN
    assert (await store.snapshot("gemini", cfg, time.time())).state is State.CLOSED
    assert health.provider_status("groq")["total_calls"] == 0
    assert health.provider_status("gemini")["total_calls"] == 1
@pytest.mark.asyncio
async def test_repeated_mid_stream_failures_open_breaker(monkeypatch):
    cfg = configure_stream_breaker(
        monkeypatch, threshold=2, cooldown=60.0
    )
    monkeypatch.setattr(settings, "retry_max_retries", 0)

    store = InMemoryBreakerStore()
    health = HealthTracker()
    calls = 0

    class FailingProvider:
        async def stream(self, _req):
            nonlocal calls
            calls += 1
            yield mk("first")
            raise ProviderError(
                502, "stream_truncated", "connection dropped", False, "groq"
            )

    providers = {"groq": FailingProvider()}
    targets = [Target("groq", "test-model")]

    for expected_failures in (1, 2):
        response = await stream_response(
            providers,
            targets,
            req_for("test-model"),
            health,
            breaker_store=store,
        )

        body = response.body_iterator

        first = await body.__anext__()
        assert "first" in first

        snapshot = await store.snapshot("groq", cfg, time.time())
        assert snapshot.consecutive_failures == expected_failures - 1

        events = [event async for event in body]

        assert len(events) == 1
        assert "[DONE]" not in "".join(events)
        assert json.loads(events[-1][6:])["error"]["code"] == "stream_truncated"

        snapshot = await store.snapshot("groq", cfg, time.time())

        assert snapshot.consecutive_failures == expected_failures

        expected_state = (
            State.CLOSED if expected_failures == 1 else State.OPEN
        )
        assert snapshot.state is expected_state

    with pytest.raises(ProviderError) as exc:
        await stream_response(
            providers,
            targets,
            req_for("test-model"),
            health,
            breaker_store=store,
        )

    assert exc.value.code == "provider_circuit_open"
    assert exc.value.status_code == 503
    assert calls == 2

@pytest.mark.asyncio
@pytest.mark.parametrize(
    "disconnect_at",
    ["headers", "body", "cancelled_send"],
)
async def test_asgi_disconnect_releases_half_open_probe(
    monkeypatch, disconnect_at
):
    cfg = configure_stream_breaker(
        monkeypatch,
        threshold=1,
        cooldown=0.01,
        probe_lease=60.0,
    )

    inner = InMemoryBreakerStore()

    await open_stream_breaker(
        inner, cfg, "groq", opened_at=time.time() - 5
    )

    store = RecordingBreakerStore(inner)
    health = HealthTracker()
    closed = 0
    sent = []

    class FakeProvider:
        async def stream(self, _req):
            nonlocal closed
            try:
                yield mk("first")
                yield mk("second")
                await asyncio.Event().wait()
            finally:
                await anyio.sleep(0)
                closed += 1

    response = await stream_response(
        {"groq": FakeProvider()},
        [Target("groq", "test-model")],
        req_for("test-model"),
        health,
        breaker_store=store,
    )

    before = await store.snapshot(
        "groq", cfg, time.time()
    )
    probe_id = inner._states["groq"].probe_id

    assert before.state is State.HALF_OPEN
    assert probe_id is not None

    scope = {
        "type": "http",
        "asgi": {
            "version": "3.0",
            "spec_version": "2.4",
        },
        "http_version": "1.1",
        "method": "POST",
        "path": "/v1/chat/completions",
        "headers": [],
    }

    async def receive():
        await asyncio.Event().wait()

    with anyio.CancelScope() as cancel_scope:

        async def send(message):
            if (
                disconnect_at == "headers"
                and message["type"] == "http.response.start"
            ):
                raise OSError("client disconnected")

            if message["type"] == "http.response.body":
                if sent and disconnect_at == "body":
                    raise OSError("client disconnected")

                if sent and disconnect_at == "cancelled_send":
                    cancel_scope.cancel()
                    await anyio.sleep(0)

                sent.append(message["body"])

        if disconnect_at == "cancelled_send":
            await response(scope, receive, send)
        else:
            with pytest.raises(ClientDisconnect):
                await response(scope, receive, send)

    assert closed == 1

    if disconnect_at != "headers":
        assert len(sent) == 1
        assert b"first" in sent[0]

    after = await store.snapshot(
        "groq", cfg, time.time()
    )

    assert after.state is State.HALF_OPEN
    assert (
        after.consecutive_failures
        == before.consecutive_failures
    )

    assert inner._states["groq"].probe_id is None

    assert store.events == [
        "acquire",
        ("release", probe_id),
    ]

    assert health.snapshot()["data"] == []

    # Repeated closure must not record another outcome.
    await response.body_iterator.aclose()
    await response.upstream.aclose()

    assert closed == 1
    assert store.events == [
        "acquire",
        ("release", probe_id),
    ]

    replacement = await store.acquire(
        "groq", cfg, time.time()
    )

    assert replacement.allowed
    assert replacement.probe
    assert replacement.probe_id != probe_id

    await store.release(
        "groq", replacement.probe_id
    )