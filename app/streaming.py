import json
import logging
from typing import AsyncIterator

from fastapi.responses import StreamingResponse

from app.providers.base import Provider, ProviderError
from app.schemas import ChatCompletionChunk, ChatCompletionRequest, ErrorBody, ErrorResponse

logger = logging.getLogger("uvicorn.error")


def sse(data: str) -> str:
    """Format one Server-Sent Event."""
    return f"data: {data}\n\n"


async def sse_stream(
    first: ChatCompletionChunk, rest: AsyncIterator[ChatCompletionChunk]
):
    """Turn provider chunks into SSE text, always closing the upstream stream.

    Closing in `finally` covers all three exits: normal completion, a provider
    failure mid-stream, and the client disconnecting (Starlette cancels this
    generator, which runs the finally block).
    """
    completed = False
    try:
        yield sse(first.model_dump_json(exclude_none=True))
        async for chunk in rest:
            yield sse(chunk.model_dump_json(exclude_none=True))
        yield sse("[DONE]")
        completed = True
    except ProviderError as e:
        # Headers are already sent, so report the failure as an event.
        # No [DONE] follows, so clients can tell the stream did not finish.
        body = ErrorResponse(
            error=ErrorBody(message=e.message, type="provider_error", code=e.code)
        )
        yield sse(json.dumps(body.model_dump()))
    finally:
        await rest.aclose()
        logger.info("SSE stream closed (completed=%s)", completed)


async def stream_response(
    provider: Provider, req: ChatCompletionRequest
) -> StreamingResponse:
    agen = provider.stream(req)
    try:
        # Read the first chunk BEFORE returning, so errors that happen before
        # any text (bad key, 503, unsupported input) become normal JSON errors.
        first = await agen.__anext__()
    except StopAsyncIteration:
        raise ProviderError(
            502, "empty_response", "Provider returned no data", False
        ) from None
    return StreamingResponse(
        sse_stream(first, agen),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )