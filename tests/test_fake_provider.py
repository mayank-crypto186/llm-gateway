import time

import httpx
import pytest
from tools.fake_provider import main as fake_provider_main

REQ = {"model": "fake-model", "messages": [{"role": "user", "content": "say hello please"}]}


async def post(fake, headers=None, json=None, timeout=5):
    async with httpx.AsyncClient(timeout=timeout) as c:
        return await c.post(fake.chat_url, json=json or REQ, headers=headers or {})


async def test_default_response_is_openai_shaped(fake_provider):
    r = await post(fake_provider)
    assert r.status_code == 200
    body = r.json()
    assert body["choices"][0]["message"]["content"] == "Hello from the fake provider"
    assert body["usage"]["prompt_tokens"] == 3
    assert body["usage"]["total_tokens"] == body["usage"]["prompt_tokens"] + body["usage"]["completion_tokens"]


async def test_latency_is_applied(fake_provider):
    fake_provider.set(latency_ms=300)
    t = time.perf_counter()
    await post(fake_provider)
    assert time.perf_counter() - t >= 0.28


async def test_fail_next_then_recover(fake_provider):
    fake_provider.set(fail_next=2, error_status=503)
    statuses = [(await post(fake_provider)).status_code for _ in range(3)]
    assert statuses == [503, 503, 200]


async def test_script_runs_in_order_and_sets_retry_after(fake_provider):
    fake_provider.set(script=["500", "429", "ok"], retry_after=3)
    r1, r2, r3 = [await post(fake_provider) for _ in range(3)]
    assert (r1.status_code, r2.status_code, r3.status_code) == (500, 429, 200)
    assert r2.headers["retry-after"] == "3"


async def test_error_rate_extremes(fake_provider):
    fake_provider.set(error_rate=1.0, error_status=500)
    assert (await post(fake_provider)).status_code == 500
    fake_provider.set(error_rate=0.0)
    assert (await post(fake_provider)).status_code == 200


async def test_seeded_error_rate_is_repeatable(fake_provider):
    async def run():
        fake_provider.set(error_rate=0.5, seed=42)
        return [(await post(fake_provider)).status_code for _ in range(10)]

    assert await run() == await run()


async def test_stats_count_calls(fake_provider):
    fake_provider.set(fail_next=1)
    for _ in range(3):
        await post(fake_provider)
    stats = fake_provider.stats()
    assert stats["total"] == 3
    assert stats["by_status"] == {"500": 1, "200": 2}


async def test_header_can_force_status_for_one_request(fake_provider):
    r = await post(fake_provider, headers={"X-Fake-Status": "429"})
    assert r.status_code == 429
    assert (await post(fake_provider)).status_code == 200


async def test_stream_ends_with_done(fake_provider):
    lines = []
    async with httpx.AsyncClient(timeout=5) as c:
        async with c.stream("POST", fake_provider.chat_url, json={**REQ, "stream": True}) as r:
            assert r.headers["content-type"].startswith("text/event-stream")
            async for line in r.aiter_lines():
                if line:
                    lines.append(line)
    assert lines[-1] == "data: [DONE]"
    assert len(lines) > 3


async def test_stream_include_usage(fake_provider):
    last_chunk = None
    async with httpx.AsyncClient(timeout=5) as c:
        async with c.stream("POST", fake_provider.chat_url,
                            json={**REQ, "stream": True, "stream_options": {"include_usage": True}}) as r:
            async for line in r.aiter_lines():
                if line.startswith("data: {"):
                    last_chunk = line
    assert '"usage"' in last_chunk


async def test_stream_cut_mid_way_has_no_done(fake_provider):
    fake_provider.set(stream_cut_after=2)
    lines = []
    with pytest.raises((httpx.RemoteProtocolError, httpx.ReadError)):
        async with httpx.AsyncClient(timeout=5) as c:
            async with c.stream("POST", fake_provider.chat_url, json={**REQ, "stream": True}) as r:
                async for line in r.aiter_lines():
                    if line:
                        lines.append(line)
    assert "data: [DONE]" not in lines
    assert len(lines) >= 1  # got some chunks before the drop


async def test_hang_triggers_client_timeout(fake_provider):
    fake_provider.set(script=["hang"], hang_seconds=1.5)
    with pytest.raises(httpx.ReadTimeout):
        await post(fake_provider, timeout=0.3)


async def test_hold_timeout_releases_fake_provider_for_next_request(
    fake_provider, monkeypatch
):
    monkeypatch.setattr(fake_provider_main, "HOLD_RESPONSE_TIMEOUT_SECONDS", 0.01)
    fake_provider.set(hold_response=True)

    timed_out = await post(fake_provider)

    assert timed_out.status_code == 504
    state = fake_provider.app.state.fake_provider
    assert state.behavior.hold_response is False
    assert state.release_request.is_set()

    subsequent = await post(fake_provider)
    assert subsequent.status_code == 200


async def test_reset_restores_defaults(fake_provider):
    fake_provider.set(error_rate=1.0, latency_ms=500)
    fake_provider.reset()
    assert (await post(fake_provider)).status_code == 200


def test_unknown_setting_is_rejected(fake_provider):
    r = httpx.post(f"{fake_provider.base_url}/_control", json={"nope": 1})
    assert r.status_code == 400
