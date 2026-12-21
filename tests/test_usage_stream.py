import json
import time
from decimal import Decimal
from types import SimpleNamespace

import httpx
import pytest
import respx

from app.pricing import build_prices
from app.providers.groq import GroqProvider
from app.providers.base import ProviderError
from app.providers.gemini import GeminiProvider, parse_response, usage_from_metadata
from app.router import Target
from app.schemas import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatMessage,
    DeltaMessage,
    StreamChoice,
    Usage,
)
from app.streaming import sse_stream
from app.usage_log import UsageContext, make_stream_usage_hook

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_STREAM_PATH = "/v1beta/models/gemini-test:streamGenerateContent"
SSE_HEADERS = {"content-type": "text/event-stream"}
USAGE = Usage(prompt_tokens=6, completion_tokens=34, total_tokens=40)


def chunk(text=None, finish=None, usage=None):
    delta = DeltaMessage(content=text) if text is not None else DeltaMessage()
    return ChatCompletionChunk(
        id="c",
        created=1,
        model="m",
        choices=[StreamChoice(delta=delta, finish_reason=finish)],
        usage=usage,
    )


def usage_only(usage):
    return ChatCompletionChunk(id="c", created=1, model="m", choices=[], usage=usage)


def upstream(items, error=None):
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


async def run(first, items, error=None, hook=None):
    summaries = []
    rest, state = upstream(items, error)
    events = [
        e
        async for e in sse_stream(
            first, rest, usage_hook=(lambda s: summaries.append(s)) if hook is None else hook
        )
    ]
    return events, summaries, state


# ---------- sse_stream: the hook and the usage it carries ----------
@pytest.mark.parametrize("late", [Usage(), Usage(total_tokens=7), Usage(prompt_tokens=5)])
async def test_incomplete_event_keeps_latest_complete_breakdown(late):
    first = chunk("hello", usage=Usage(prompt_tokens=1, completion_tokens=1))
    events, summaries, _ = await run(first, [
        chunk(finish="stop"), usage_only(USAGE), usage_only(late),
    ])
    assert events[-1] == "data: [DONE]\n\n"
    (summary,) = summaries
    assert summary.usage == USAGE


@pytest.mark.asyncio
async def test_hook_gets_a_summary_when_the_stream_completes():
    events, summaries, state = await run(chunk("Hel"), [chunk("lo"), chunk(None, "stop", USAGE)])
    (summary,) = summaries
    assert (summary.outcome, summary.chunks, summary.text) == ("completed", 3, "Hello")
    assert summary.usage == USAGE
    assert summary.error_code is None
    assert events[-1] == "data: [DONE]\n\n"
    assert state["closed"]


@pytest.mark.asyncio
async def test_usage_never_reaches_the_client():
    events, summaries, _ = await run(
        chunk("Hel"), [chunk("lo"), chunk(None, "stop", USAGE), usage_only(USAGE)]
    )
    assert len(events) == 4  # three chunks and [DONE]: the usage-only chunk is not sent
    assert not any('"usage"' in e for e in events)
    assert summaries[0].usage == USAGE
    assert summaries[0].chunks == 3


@pytest.mark.asyncio
async def test_hook_sees_a_provider_failure_mid_stream():
    error = ProviderError(504, "provider_timeout", "stalled", True, "gemini")
    events, summaries, _ = await run(chunk("Hel"), [chunk("lo")], error)
    (summary,) = summaries
    assert (summary.outcome, summary.error_code, summary.text) == (
        "error",
        "provider_timeout",
        "Hello",
    )
    assert not any("[DONE]" in e for e in events)


@pytest.mark.asyncio
async def test_hook_sees_an_unexpected_failure_mid_stream():
    events, summaries, _ = await run(chunk("Hel"), [], RuntimeError("secret detail"))
    (summary,) = summaries
    assert (summary.outcome, summary.error_code) == ("error", "stream_internal_error")
    assert "secret" not in "".join(events)


@pytest.mark.asyncio
async def test_hook_sees_a_client_disconnect():
    summaries = []
    rest, state = upstream([chunk(str(i)) for i in range(10)])
    stream = sse_stream(chunk("a"), rest, usage_hook=summaries.append)
    await stream.__anext__()
    await stream.__anext__()
    await stream.aclose()  # what a client disconnect triggers
    (summary,) = summaries
    assert summary.outcome == "disconnected"
    assert summary.text == "a0"
    assert state["closed"]


@pytest.mark.asyncio
async def test_a_failing_hook_does_not_break_the_stream():
    def broken(summary):
        raise RuntimeError("hook exploded")

    events, _, _ = await run(chunk("Hel"), [chunk("lo", "stop")], hook=broken)
    assert events[-1] == "data: [DONE]\n\n"


# ---------- Gemini streams carry usage on the finish chunk ----------
def sse_body(*events):
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events).encode()


@pytest.mark.parametrize("layout", ["nested", "top", "both", "partial", "conflict", "cached", "late"])
async def test_groq_stream_usage_layouts(layout, caplog):
    counts = dict(prompt_tokens=5, completion_tokens=2, total_tokens=7)
    base = dict(id="chat", model="test", created=1)
    finish = dict(base, choices=[{"delta": {"content": "hi"}, "finish_reason": "stop"}])
    events = [finish]
    if layout == "late":
        events.append(dict(base, choices=[]))
    if layout in ("top", "both", "conflict", "cached"):
        finish["usage"] = counts
    if layout == "partial":
        finish["usage"] = {"total_tokens": 7}
    if layout != "top":
        nested = counts.copy()
        if layout == "conflict":
            nested.update(completion_tokens=9, total_tokens=14)
        if layout == "cached":
            nested["prompt_tokens_details"] = {"cached_tokens": 3}
        events[-1]["x_groq"] = {"usage": nested}

    def send(request):
        assert json.loads(request.content)["stream"] is True
        return httpx.Response(200, content=sse_body(*events) + b"data: [DONE]\n\n")

    async with httpx.AsyncClient(transport=httpx.MockTransport(send)) as client:
        source = GroqProvider(api_key="test", client=client).stream(stream_req())
        summaries = []
        output = [s async for s in sse_stream(await anext(source), source, usage_hook=summaries.append)]
    assert len(output) == 2 and output[-1] == "data: [DONE]\n\n"
    assert "usage" not in output[0] and "x_groq" not in output[0]
    (summary,) = summaries
    assert summary.text == "hi"
    if layout == "cached":
        counts["prompt_tokens_details"] = {"cached_tokens": 3}
    assert summary.usage == Usage(**counts)
    assert ("Conflicting Groq usage" in caplog.text) == (layout == "conflict")


@pytest.mark.parametrize("invalid", [True, -1, 1.5, "2", None])
@pytest.mark.parametrize("top", [None, {"prompt_tokens": 5}, {
    "prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7,
    "prompt_tokens_details": {"cached_tokens": 1},
}])
async def test_groq_ignores_invalid_nested_counts(invalid, top, caplog):
    event = dict(id="chat", model="test", created=1,
                 choices=[{"delta": {"content": "hi"}, "finish_reason": "stop"}],
                 x_groq={"usage": {"prompt_tokens": 5, "completion_tokens": invalid}})
    if top is not None:
        event["usage"] = top
    body = sse_body(event) + b"data: [DONE]\n\n"
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=body))
    async with httpx.AsyncClient(transport=transport) as client:
        source = GroqProvider(api_key="test", client=client).stream(stream_req())
        summaries = []
        output = [s async for s in sse_stream(await anext(source), source, usage_hook=summaries.append)]
    assert output[-1] == "data: [DONE]\n\n"
    assert "usage" not in output[0] and "x_groq" not in output[0]
    (summary,) = summaries
    assert summary.text == "hi" and summary.outcome == "completed"
    assert summary.usage == (Usage(**top) if top and "completion_tokens" in top else None)
    assert "Ignoring malformed nested Groq usage" in caplog.text


@pytest.mark.parametrize("nested", [{}, {"prompt_tokens": 5}, {"total_tokens": 7},
                                     {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 8},
                                     {"prompt_tokens": 5, "completion_tokens": 2,
                                      "prompt_tokens_details": {"cached_tokens": 3}}])
async def test_groq_preserves_complete_top_usage(nested):
    top = dict(prompt_tokens=5, completion_tokens=2, total_tokens=7,
               prompt_tokens_details={"cached_tokens": 0})
    event = dict(id="chat", model="test", created=1, choices=[{"delta": {"content": "hi"}}],
                 usage=top, x_groq={"usage": nested})
    body = sse_body(event) + b"data: [DONE]\n\n"
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=body))
    async with httpx.AsyncClient(transport=transport) as client:
        provider = GroqProvider(api_key="test", client=client)
        (result,) = [item async for item in provider.stream(stream_req())]
    assert result.usage == Usage(**top)


@pytest.mark.parametrize("body", [
    b"data: {broken\n\n",
    sse_body({"id": "chat", "model": "test", "created": 1, "choices": [],
              "usage": {"prompt_tokens": -1},
              "x_groq": {"usage": {"prompt_tokens": 5, "completion_tokens": 2}}}),
])
async def test_groq_rejects_invalid_json_or_top_level_usage(body):
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=body))
    async with httpx.AsyncClient(transport=transport) as client:
        source = GroqProvider(api_key="test", client=client).stream(stream_req())
        with pytest.raises(ProviderError) as exc:
            await anext(source)
        assert exc.value.code == "invalid_stream_data"


def stream_req():
    return ChatCompletionRequest(
        model="gemini-test", messages=[ChatMessage(role="user", content="hi")], stream=True
    )


TEXT_EVENT = {"candidates": [{"content": {"role": "model", "parts": [{"text": "Hel"}]}}]}


@pytest.mark.parametrize("separate", [True, False])
async def test_gemini_snapshot_survives_disconnect_on_first_content(separate):
    meta = {"usageMetadata": {"promptTokenCount": 6, "candidatesTokenCount": 2}}
    events = [meta, TEXT_EVENT] if separate else [{**TEXT_EVENT, **meta}]
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=sse_body(*events)))
    async with httpx.AsyncClient(transport=transport) as client:
        source = GeminiProvider(api_key="test", client=client).stream(stream_req())
        first = await anext(source)
        assert first.choices[0].delta.role == "assistant"
        summaries = []
        output = sse_stream(first, source, usage_hook=summaries.append)
        assert "usage" not in await anext(output)
        text = await anext(output)
        assert "Hel" in text and "usage" not in text
        await output.aclose()
    (summary,) = summaries
    assert summary.outcome == "disconnected"
    assert summary.usage == Usage(prompt_tokens=6, completion_tokens=2, total_tokens=8)


def final_event(**extra):
    return {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": "lo"}]},
                "finishReason": "STOP",
            }
        ],
        **extra,
    }


@pytest.mark.asyncio
@respx.mock
async def test_gemini_finish_chunk_carries_usage():
    meta = {"usageMetadata": {"promptTokenCount": 6, "candidatesTokenCount": 8, "totalTokenCount": 40}}
    respx.route(method="POST", path=GEMINI_STREAM_PATH).mock(
        return_value=httpx.Response(
            200, content=sse_body(TEXT_EVENT, final_event(**meta)), headers=SSE_HEADERS
        )
    )
    provider = GeminiProvider(api_key="k", base_url=GEMINI_BASE)
    chunks = [c async for c in provider.stream(stream_req())]
    assert chunks[-1].choices[0].finish_reason == "stop"
    # completion = total - prompt, so thinking tokens are included
    assert chunks[-1].usage == Usage(prompt_tokens=6, completion_tokens=34, total_tokens=40)
    assert chunks[-2].choices[0].delta.content == "lo"
    assert chunks[-2].usage == chunks[-1].usage
    assert all(c.usage is None for c in chunks[:-2])
    await provider.aclose()


@pytest.mark.asyncio
@respx.mock
async def test_gemini_stream_without_metadata_has_no_usage():
    respx.route(method="POST", path=GEMINI_STREAM_PATH).mock(
        return_value=httpx.Response(
            200, content=sse_body(TEXT_EVENT, final_event()), headers=SSE_HEADERS
        )
    )
    provider = GeminiProvider(api_key="k", base_url=GEMINI_BASE)
    chunks = [c async for c in provider.stream(stream_req())]
    assert all(c.usage is None for c in chunks)
    await provider.aclose()


@pytest.mark.parametrize(
    "meta, expected",
    [
        (None, None),
        ({}, None),
        ({"promptTokenCount": 0, "totalTokenCount": 0}, None),
        ({"promptTokenCount": 5, "totalTokenCount": 12}, Usage(prompt_tokens=5, completion_tokens=7, total_tokens=12)),
        ({"promptTokenCount": 5}, None),
        ({"candidatesTokenCount": 2}, None),
        ({"totalTokenCount": 7}, None),
        ({"promptTokenCount": 5, "candidatesTokenCount": 2}, Usage(prompt_tokens=5, completion_tokens=2, total_tokens=7)),
        ({"promptTokenCount": 5, "candidatesTokenCount": 0}, Usage(prompt_tokens=5, completion_tokens=0, total_tokens=5)),
    ],
)
def test_usage_from_metadata(meta, expected):
    assert usage_from_metadata(meta) == expected


@pytest.mark.parametrize("explicit_total", [False, True])
def test_gemini_usage_breakdown(explicit_total):
    meta = dict(promptTokenCount=5, cachedContentTokenCount=2, candidatesTokenCount=3,
                thoughtsTokenCount=4, toolUsePromptTokenCount=1)
    if explicit_total:
        meta["totalTokenCount"] = 13
    usage = usage_from_metadata(meta)
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (6, 7, 13)
    assert usage.prompt_tokens_details.cached_tokens == 2
    assert parse_response(final_event(usageMetadata=meta), "gem-x").usage == usage


@pytest.mark.parametrize("fields", [
    {"promptTokenCount": True}, {"candidatesTokenCount": False},
    {"candidatesTokenCount": -1}, {"candidatesTokenCount": 1.5},
    {"candidatesTokenCount": None}, {"totalTokenCount": "7"},
    {"thoughtsTokenCount": -1}, {"toolUsePromptTokenCount": True},
    {"cachedContentTokenCount": 6}, {"totalTokenCount": 6},
    {"totalTokenCount": 7, "thoughtsTokenCount": 1},
    {"totalTokenCount": 9, "thoughtsTokenCount": 1, "toolUsePromptTokenCount": 0},
])
def test_invalid_gemini_usage(fields):
    meta = {"promptTokenCount": 5, "candidatesTokenCount": 2, **fields}
    with pytest.raises(ValueError):
        usage_from_metadata(meta)
    with pytest.raises(ProviderError) as error:
        parse_response(final_event(usageMetadata=meta), "gem-x")
    assert error.value.status_code == 502


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize("candidates,source", [(3, "provider"), (None, "estimated")])
async def test_gemini_usage_after_finish_without_total(candidates, source):
    meta = {"promptTokenCount": 5}
    if candidates is not None:
        meta["candidatesTokenCount"] = candidates
    respx.route(method="POST", path=GEMINI_STREAM_PATH).mock(
        return_value=httpx.Response(
            200, content=sse_body(TEXT_EVENT, final_event(), {"usageMetadata": meta}),
            headers=SSE_HEADERS,
        )
    )
    provider = GeminiProvider(api_key="k", base_url=GEMINI_BASE)
    try:
        stream = provider.stream(stream_req())
        hook, recorder, _ = make_hook()
        events = [event async for event in sse_stream(
            await anext(stream), stream, usage_hook=lambda summary: hook(TARGET, 0, summary)
        )]
    finally:
        await provider.aclose()
    assert events[-1] == "data: [DONE]\n\n"
    assert all('"usage"' not in event for event in events)
    (record,) = recorder.records
    assert record.usage_source == source
    assert record.completion_tokens > 0
    if candidates is not None:
        assert (record.prompt_tokens, record.completion_tokens, record.total_tokens) == (5, 3, 8)


# ---------- the hook that writes the record ----------
class RecordingLogger:
    def __init__(self):
        self.records = []

    def log(self, record):
        self.records.append(record)
        return True


PRICES = build_prices(
    {
        "models": {
            "gem-x": {
                "provider": "gemini",
                "input": 1.0,
                "output": 4.0,
                "as_of": "2026-12-01",
                "source": "https://example.com/pricing",
            }
        }
    },
    {"groq", "gemini"},
)
TARGET = Target("gemini", "gem-x")
MESSAGES = [ChatMessage(role="user", content="hi")]


def make_hook(prices=PRICES):
    recorder = RecordingLogger()
    ctx = UsageContext(key_id="key-1", requested_model="chain", started=time.monotonic(), request_id="r1")
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(usage_logger=recorder, prices=prices))
    )
    return make_stream_usage_hook(request, ctx, MESSAGES), recorder, ctx


def summary(outcome="completed", text="Hello there friend", usage=None, error_code=None):
    return SimpleNamespace(outcome=outcome, chunks=3, text=text, usage=usage, error_code=error_code)


def test_provider_usage_is_recorded_and_priced():
    hook, recorder, ctx = make_hook()
    hook(TARGET, 1, summary(usage=Usage(prompt_tokens=5, completion_tokens=2, total_tokens=7)))
    (record,) = recorder.records
    assert (record.status, record.streamed, record.fallbacks) == ("ok", True, 1)
    assert (record.prompt_tokens, record.completion_tokens, record.total_tokens) == (5, 2, 7)
    assert record.usage_source == "provider"
    assert record.cost_usd == Decimal("0.000013")  # 5 * 1.0 / 1e6 + 2 * 4.0 / 1e6
    assert (record.provider, record.model, record.requested_model) == ("gemini", "gem-x", "chain")
    assert ctx.logged is True


def test_missing_usage_is_estimated_from_the_streamed_text():
    hook, recorder, _ = make_hook()
    hook(TARGET, 0, summary())
    (record,) = recorder.records
    # heuristic (the suite disables tiktoken): prompt 3 + 1 + 1 + 3 = 8; "Hello there friend" = 18 bytes -> 5
    assert (record.prompt_tokens, record.completion_tokens, record.total_tokens) == (8, 5, 13)
    assert record.usage_source == "estimated"


@pytest.mark.parametrize(
    "outcome, status", [("completed", "ok"), ("error", "error"), ("disconnected", "disconnected")]
)
def test_outcomes_map_to_statuses(outcome, status):
    hook, recorder, _ = make_hook()
    hook(TARGET, 0, summary(outcome=outcome, error_code="stream_truncated" if outcome == "error" else None))
    assert recorder.records[0].status == status


def test_an_unpriced_model_has_an_unknown_cost():
    hook, recorder, _ = make_hook()
    hook(Target("gemini", "other-model"), 0, summary())
    assert recorder.records[0].cost_usd is None


def test_no_price_table_means_no_cost():
    hook, recorder, _ = make_hook(prices=None)
    hook(TARGET, 0, summary())
    assert recorder.records[0].cost_usd is None


def test_a_request_that_was_already_logged_is_not_logged_twice():
    hook, recorder, ctx = make_hook()
    ctx.logged = True
    hook(TARGET, 0, summary())
    assert recorder.records == []


def test_creating_the_hook_marks_the_request_as_streamed():
    _, _, ctx = make_hook()
    assert ctx.streamed is True
