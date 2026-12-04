"""Reusable respx helpers that fake provider HTTP APIs, so tests never hit the real network.

Both Groq and Gemini's OpenAI-compatible endpoint use the OpenAI chat format, so one set of
helpers covers them. Pass the exact URL your adapter calls.

    import respx
    from tests.helpers.provider_mocks import mock_chat, mock_stream, mock_error

    @respx.mock
    async def test_something():
        mock_chat(respx, GROQ_URL, "hello")
        ...
"""
import json

import httpx

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


def chat_completion_body(content: str, model: str = "test-model", prompt_tokens: int = 10, completion_tokens: int = 5) -> dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def sse_body(pieces: list[str], model: str = "test-model") -> str:
    """Build an OpenAI-style SSE stream: one chunk per piece, a final stop chunk, then [DONE]."""
    lines = []
    for p in pieces:
        chunk = {"id": "chatcmpl-test", "object": "chat.completion.chunk", "created": 0, "model": model,
                 "choices": [{"index": 0, "delta": {"content": p}, "finish_reason": None}]}
        lines.append(f"data: {json.dumps(chunk)}\n\n")
    stop = {"id": "chatcmpl-test", "object": "chat.completion.chunk", "created": 0, "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
    lines.append(f"data: {json.dumps(stop)}\n\n")
    lines.append("data: [DONE]\n\n")
    return "".join(lines)


def mock_chat(router, url: str, content: str = "hello", **kwargs):
    """Mock a successful non-streaming completion."""
    return router.post(url).mock(return_value=httpx.Response(200, json=chat_completion_body(content, **kwargs)))


def mock_stream(router, url: str, pieces: list[str] | None = None):
    """Mock a successful streaming completion."""
    body = sse_body(pieces or ["Hel", "lo"])
    return router.post(url).mock(
        return_value=httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})
    )


def mock_error(router, url: str, status: int = 500, message: str = "provider error", headers: dict | None = None):
    """Mock a provider error (use 429 and 5xx to test retries/fallback in Week 2)."""
    return router.post(url).mock(
        return_value=httpx.Response(status, json={"error": {"message": message}}, headers=headers or {})
    )


def mock_sequence(router, url: str, responses: list[httpx.Response]):
    """Return different responses on successive calls, e.g. [500, 500, 200] to test retries."""
    return router.post(url).mock(side_effect=responses)
