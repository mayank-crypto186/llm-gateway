import json
import logging
from typing import AsyncIterator

from fastapi.responses import StreamingResponse

from app.providers.base import Provider, ProviderError
from app.resilience import call_with_retries
from app.schemas import ChatCompletionChunk, ChatCompletionRequest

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
        # Headers are already sent, so report the failure as an event, using the
        # same error body as non-streaming responses. No [DONE] follows, so
        # clients can tell the stream did not finish.
        yield sse(json.dumps(e.to_dict()))
    finally:
        await rest.aclose()
        logger.info("SSE stream closed (completed=%s)", completed)


async def stream_response(
    provider: Provider, req: ChatCompletionRequest
) -> StreamingResponse:
    async def open_stream():
        """Start the provider stream and read its first chunk.

        Retries wrap only this step. Once the first chunk reaches the client,
        a retry would repeat or contradict text already sent, so mid-stream
        failures are never retried.
        """
        agen = provider.stream(req)
        try:
            first = await agen.__anext__()
        except StopAsyncIteration:
            raise ProviderError(
                502, "empty_response", "Provider returned no data", False, provider.name
            ) from None
        except BaseException:
            await agen.aclose()  # also covers cancellation (client disconnect)
            raise
        return first, agen

    first, agen = await call_with_retries(open_stream, provider=provider.name)
    return StreamingResponse(
        sse_stream(first, agen),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )