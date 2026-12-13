import json
import logging
from contextlib import nullcontext
from typing import AsyncIterator

from fastapi.responses import StreamingResponse

from app.breaker import CircuitBreakers, guarded
from app.providers.base import Provider, ProviderError
from app.resilience import call_with_fallback
from app.router import Target
from app.schemas import ChatCompletionChunk, ChatCompletionRequest

logger = logging.getLogger("uvicorn.error")


def sse(data: str) -> str:
    """Format one Server-Sent Event."""
    return f"data: {data}\n\n"


async def sse_stream(
    first: ChatCompletionChunk,
    rest: AsyncIterator[ChatCompletionChunk],
):
    """Turn provider chunks into SSE text.

    Always close the upstream stream on completion,
    provider failure, or client disconnection.
    """
    completed = False

    try:
        yield sse(first.model_dump_json(exclude_none=True))

        async for chunk in rest:
            yield sse(chunk.model_dump_json(exclude_none=True))

        yield sse("[DONE]")
        completed = True

    except ProviderError as e:
        # Headers have already been sent.
        # Report the failure without retrying or falling back.
        # Do not send [DONE] for an incomplete stream.
        yield sse(json.dumps(e.to_dict()))

    finally:
        await rest.aclose()
        logger.info("SSE stream closed (completed=%s)", completed)


async def stream_response(
    providers: dict[str, Provider],
    targets: list[Target],
    req: ChatCompletionRequest,
    health=None,
    breakers: CircuitBreakers | None = None,
) -> StreamingResponse:
    """Open a provider stream (with fallback) and wrap it as an SSE response.

    `health` (the provider health tracker) and `breakers` are optional: when
    None, that part is skipped. Order of wrapping, outside to inside:
    fallback -> circuit breaker -> opening the stream -> health tracking.
    """

    async def tracked_stream(target: Target):
        """Track the provider for the entire streaming lifecycle."""
        provider = providers[target.provider]

        tracking = health.track(target.provider) if health is not None else nullcontext()
        async with tracking:
            agen = provider.stream(req.model_copy(update={"model": target.model}))

            received_chunk = False

            try:
                async for chunk in agen:
                    received_chunk = True
                    yield chunk

                if not received_chunk:
                    raise ProviderError(
                        502,
                        "empty_response",
                        "Provider returned no data",
                        False,
                        provider.name,
                    )
            finally:
                await agen.aclose()

    async def open_stream(target: Target):
        """Start a stream and read its first chunk.

        Retries, the circuit breaker and fallback apply only to this step.
        Once a first chunk is obtained, mid-stream failures are not retried,
        counted by the breaker, or redirected.
        """
        agen = tracked_stream(target)

        try:
            first = await agen.__anext__()
        except BaseException:
            await agen.aclose()
            raise

        return first, agen

    (first, agen), target, fallbacks = await call_with_fallback(
        targets,
        guarded(breakers, open_stream),
        extra_fallback_codes=frozenset({
            "stream_truncated",
            "empty_response",
        }),
    )

    return StreamingResponse(
        sse_stream(first, agen),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Gateway-Provider": target.provider,
            "X-Gateway-Model": target.model,
            "X-Gateway-Fallbacks": str(fallbacks),
        },
    )