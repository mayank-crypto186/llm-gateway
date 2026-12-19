"""Regression coverage for Week 3 Day 3 review corrections."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from pydantic import ValidationError

from app.config import Settings, settings
from app.providers.base import ProviderError
from app.providers.gemini import GeminiProvider
from app.schemas import ChatCompletionChunk, ChatCompletionRequest, Usage
from app.streaming import StreamTextBuffer, sse_stream, stream_response
from app.tokens import resolve_usage
from app.usage_log import SCHEMA_SQL, UsageLogger, UsageRecord


@pytest.mark.parametrize(
    "name,value",
    [
        ("usage_log_queue_size", 0),
        ("usage_log_queue_size", -1),
        ("usage_log_batch_size", 0),
        ("usage_log_batch_size", -1),
        ("usage_log_flush_interval", 0),
        ("usage_log_flush_interval", -0.1),
        ("usage_log_flush_interval", float("inf")),
        ("usage_log_flush_interval", float("nan")),
        ("usage_log_stream_buffer_bytes", 0),
        ("usage_log_stream_buffer_bytes", -1),
    ],
)
def test_usage_settings_require_positive_finite_values(name, value):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{name: value})


def test_usage_settings_accept_positive_environment_values(monkeypatch):
    monkeypatch.setenv("USAGE_LOG_QUEUE_SIZE", "123")
    monkeypatch.setenv("USAGE_LOG_BATCH_SIZE", "12")
    monkeypatch.setenv("USAGE_LOG_FLUSH_INTERVAL", "0.2")
    monkeypatch.setenv("USAGE_LOG_STREAM_BUFFER_BYTES", "4096")
    config = Settings(_env_file=None)
    assert config.usage_log_queue_size == 123
    assert config.usage_log_batch_size == 12
    assert config.usage_log_flush_interval == 0.2
    assert config.usage_log_stream_buffer_bytes == 4096


@pytest.mark.parametrize(
    "kwargs",
    [
        {"queue_size": 0},
        {"queue_size": -1},
        {"batch_size": 0},
        {"batch_size": -1},
        {"flush_interval": 0},
        {"flush_interval": float("nan")},
        {"flush_interval": float("inf")},
        {"max_attempts": 0},
        {"retry_delay": -1},
        {"acquire_timeout": 0},
    ],
)
def test_direct_usage_logger_construction_validates_bounds(kwargs):
    with pytest.raises(ValueError):
        UsageLogger(None, **kwargs)


@pytest.mark.parametrize(
    "field", ["prompt_tokens", "completion_tokens", "total_tokens"]
)
@pytest.mark.parametrize("value", [-1, True, 1.25, "3"])
def test_usage_schema_rejects_invalid_counts(field, value):
    with pytest.raises(ValidationError):
        Usage(**{field: value})


@pytest.mark.parametrize(
    "field", ["prompt_tokens", "completion_tokens", "total_tokens"]
)
@pytest.mark.parametrize("value", [-1, True, 1.25, "3", 2_147_483_648])
def test_usage_record_rejects_invalid_postgres_token_counts(field, value):
    with pytest.raises(ValueError):
        UsageRecord(
            key_id="test-key", requested_model="test-model", status="ok",
            **{field: value},
        )


def test_usage_record_preserves_zero_and_valid_counts():
    record = UsageRecord(
        key_id="test-key", requested_model="test-model", status="ok",
        prompt_tokens=2, completion_tokens=0, total_tokens=2,
    )
    assert (record.prompt_tokens, record.completion_tokens, record.total_tokens) == (2, 0, 2)


def test_existing_schema_upgrade_is_non_destructive():
    # Real PostgreSQL verification is separate; this checks the migration SQL.
    assert "CONSTRAINT usage_logs_tokens_nonnegative CHECK" in SCHEMA_SQL
    assert "NOT VALID" in SCHEMA_SQL
    assert "prompt_tokens >= 0 AND completion_tokens >= 0 AND total_tokens >= 0" in SCHEMA_SQL


def test_stream_text_buffer_is_bounded_and_counts_all_utf8_bytes():
    buffer = StreamTextBuffer(64)
    buffer.add("é" * 32)
    assert buffer.text_bytes == 64
    assert buffer.text == "é" * 32
    assert not buffer.text_truncated

    buffer.add("a")
    assert buffer.text_truncated
    assert buffer.text == ""

    for _ in range(128):
        buffer.add("🙂" * 1024)
        assert len(buffer._buffer) == 0

    assert buffer.text_bytes == 65 + 128 * 4096


def test_overflow_uses_entire_stream_byte_count(monkeypatch):
    monkeypatch.setattr("app.tokens._encoder", None)
    usage = resolve_usage(None, [], "", completion_bytes=65)
    assert usage.source == "estimated"
    assert usage.completion_tokens == 17
    assert usage.total_tokens == usage.prompt_tokens + 17


def test_provider_usage_still_wins_over_large_stream_estimate():
    reported = Usage(prompt_tokens=5, completion_tokens=6, total_tokens=11)
    usage = resolve_usage(reported, [], "", completion_bytes=100_003)
    assert usage.source == "provider"
    assert usage.completion_tokens == 6
    assert usage.total_tokens == 11


def chunk(text="", usage=None):
    return ChatCompletionChunk(
        id="stream-test",
        created=1,
        model="test-model",
        choices=[{"delta": {"content": text}}],
        usage=usage,
    )


@pytest.mark.asyncio
async def test_large_stream_preserves_client_output_and_bounded_summary(monkeypatch):
    monkeypatch.setattr(settings, "usage_log_stream_buffer_bytes", 8)
    summaries = []

    async def rest():
        for _ in range(20):
            yield chunk("é" * 10)

    events = [
        event async for event in sse_stream(
            chunk("ab"), rest(), usage_hook=summaries.append
        )
    ]
    assert events[-1] == "data: [DONE]\n\n"
    content = "".join(
        json.loads(event[6:])["choices"][0]["delta"]["content"]
        for event in events[:-1]
    )
    assert content == "ab" + "é" * 200
    (summary,) = summaries
    assert summary.outcome == "completed"
    assert summary.text == ""
    assert summary.text_truncated
    assert summary.text_bytes == 402


@pytest.mark.asyncio
@pytest.mark.parametrize("consume_first", [False, True])
async def test_response_close_reports_usage_once_and_releases_upstream(
    monkeypatch, consume_first
):
    # Exercise the actual ManagedStreamingResponse lifecycle under a deterministic
    # ASGI disconnect boundary, without depending on Starlette's scheduling.
    from fastapi.responses import StreamingResponse

    first = chunk("hello")
    closed = []

    async def source():
        try:
            yield first
            yield chunk("world")
        finally:
            closed.append(True)

    upstream = source()
    assert await anext(upstream) is first

    async def rest():
        async for item in upstream:
            yield item

    target = SimpleNamespace(provider="gemini", model="test-model")

    async def fake_fallback(*args, **kwargs):
        return (first, rest(), upstream), target, 0

    async def disconnect(self, scope, receive, send):
        if consume_first:
            await anext(self.body_iterator)

    monkeypatch.setattr("app.streaming.call_with_fallback", fake_fallback)
    monkeypatch.setattr(StreamingResponse, "__call__", disconnect)
    hook = Mock()
    response = await stream_response(
        {}, [], ChatCompletionRequest(model="test-model", messages=[]),
        health=None, usage_hook=hook,
    )
    await response({}, None, None)
    hook.assert_called_once()
    assert closed == [True]
    served, fallbacks, summary = hook.call_args.args
    assert served is target
    assert fallbacks == 0
    assert summary.outcome == "disconnected"
    assert summary.chunks == int(consume_first)
    assert summary.text == "hello"
    assert summary.text_bytes == 5


def gemini_event(text="Hello", finish=None, metadata=None):
    candidate = {"content": {"parts": [{"text": text}]}}
    if finish is not None:
        candidate["finishReason"] = finish
    data = {"candidates": [candidate]}
    if metadata is not None:
        data["usageMetadata"] = metadata
    return data


def fake_gemini_client(events):
    body = "".join(
        "data: " + json.dumps(event) + "\n\n" for event in events
    )

    async def handler(request):
        return httpx.Response(
            200, content=body.encode(), headers={"content-type": "text/event-stream"}
        )

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def gemini_request():
    return ChatCompletionRequest(
        model="test-model", messages=[{"role": "user", "content": "Hi"}],
        stream=True,
    )


@pytest.mark.asyncio
async def test_gemini_metadata_only_events_update_internal_usage():
    events = [
        {"usageMetadata": {"promptTokenCount": 5, "totalTokenCount": 5}},
        gemini_event("Hello"),
        gemini_event("", finish="STOP"),
        {"usageMetadata": {
            "promptTokenCount": 5, "totalTokenCount": 8,
            "cachedContentTokenCount": 2,
        }},
    ]
    async with fake_gemini_client(events) as client:
        provider = GeminiProvider(api_key="test", client=client)
        source = provider.stream(gemini_request())
        first = await anext(source)
        summaries = []
        output = [
            event async for event in sse_stream(
                first, source, usage_hook=summaries.append
            )
        ]
    assert output[-1] == "data: [DONE]\n\n"
    assert all('"usage"' not in event for event in output)
    (summary,) = summaries
    assert summary.outcome == "completed"
    assert summary.text == "Hello"
    assert summary.usage.prompt_tokens == 5
    assert summary.usage.completion_tokens == 3
    assert summary.usage.total_tokens == 8
    assert summary.usage.prompt_tokens_details.cached_tokens == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "event",
    [
        None,
        [],
        {"usageMetadata": None},
        {"usageMetadata": "invalid"},
        {"usageMetadata": {"promptTokenCount": -1}},
        {"usageMetadata": {"promptTokenCount": 5, "totalTokenCount": 4}},
        {"usageMetadata": {"candidatesTokenCount": -1}},
        {"usageMetadata": {"promptTokenCount": 1, "cachedContentTokenCount": 2}},
        {"candidates": [None]},
        {"candidates": [{"content": {"parts": [{"text": 123}]}}]},
    ],
)
async def test_gemini_malformed_initial_event_is_normalized(event):
    async with fake_gemini_client([event]) as client:
        provider = GeminiProvider(api_key="test", client=client)
        source = provider.stream(gemini_request())
        with pytest.raises(ProviderError) as exc:
            await anext(source)
        assert exc.value.status_code == 502
        assert exc.value.code == "invalid_stream_data"
        await source.aclose()


@pytest.mark.asyncio
async def test_gemini_malformed_metadata_after_output_is_one_sse_error():
    events = [
        gemini_event("Hello"),
        {"usageMetadata": {"promptTokenCount": -1}},
    ]
    async with fake_gemini_client(events) as client:
        provider = GeminiProvider(api_key="test", client=client)
        source = provider.stream(gemini_request())
        first = await anext(source)
        summaries = []
        output = [
            event async for event in sse_stream(first, source, usage_hook=summaries.append)
        ]
    assert '"content":"Hello"' in "".join(output)
    assert "data: [DONE]\n\n" not in output
    errors = [
        json.loads(event[6:])["error"]
        for event in output
        if "error" in json.loads(event[6:])
    ]
    assert len(errors) == 1
    assert errors[0]["code"] == "invalid_stream_data"
    (summary,) = summaries
    assert summary.outcome == "error"
    assert summary.error_code == "invalid_stream_data"
    assert summary.text == "Hello"
