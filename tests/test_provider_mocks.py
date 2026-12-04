"""Self-tests for the mock helpers, plus a template Person A can copy for adapter tests.

These call the mocked URL directly with httpx. For adapter tests, replace the httpx call
with your adapter's method (e.g. `await GroqProvider(...).chat(request)`).
"""
import httpx
import pytest
import respx

from tests.helpers.provider_mocks import GROQ_URL, mock_chat, mock_error, mock_sequence, mock_stream

@pytest.mark.asyncio
@respx.mock
async def test_mock_chat_returns_openai_format():
    mock_chat(respx, GROQ_URL, "hi there", prompt_tokens=7, completion_tokens=3)
    async with httpx.AsyncClient() as c:
        r = await c.post(GROQ_URL, json={"model": "m", "messages": []})
    body = r.json()
    assert body["choices"][0]["message"]["content"] == "hi there"
    assert body["usage"]["total_tokens"] == 10

@pytest.mark.asyncio
@respx.mock
async def test_mock_stream_yields_sse_chunks_and_done():
    mock_stream(respx, GROQ_URL, ["a", "b", "c"])
    lines = []
    async with httpx.AsyncClient() as c:
        async with c.stream("POST", GROQ_URL, json={"stream": True}) as r:
            async for line in r.aiter_lines():
                if line:
                    lines.append(line)
    assert lines[0].startswith("data: ")
    assert lines[-1] == "data: [DONE]"
    assert len(lines) == 5  # 3 pieces + stop chunk + [DONE]

@pytest.mark.asyncio
@respx.mock
async def test_mock_error_returns_status():
    mock_error(respx, GROQ_URL, 429, "rate limited", headers={"retry-after": "2"})
    async with httpx.AsyncClient() as c:
        r = await c.post(GROQ_URL, json={})
    assert r.status_code == 429
    assert r.headers["retry-after"] == "2"

@pytest.mark.asyncio
@respx.mock
async def test_mock_sequence_fails_then_succeeds():
    mock_sequence(respx, GROQ_URL, [
        httpx.Response(500, json={"error": {"message": "boom"}}),
        httpx.Response(500, json={"error": {"message": "boom"}}),
        httpx.Response(200, json={"ok": True}),
    ])
    async with httpx.AsyncClient() as c:
        statuses = [(await c.post(GROQ_URL, json={})).status_code for _ in range(3)]
    assert statuses == [500, 500, 200]
