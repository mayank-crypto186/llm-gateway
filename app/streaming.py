
import json
import logging
from typing import AsyncIterator

from fastapi.responses import StreamingResponse

from app.breaker import BreakerConfig, CircuitBreakers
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
    upstream=None,
):
    """Send chunks and close the upstream stream."""
    completed = False

    try:
        yield sse(first.model_dump_json(exclude_none=True))

        async for chunk in rest:
            yield sse(chunk.model_dump_json(exclude_none=True))

        yield sse("[DONE]")
        completed = True

    except ProviderError as err:
        yield sse(json.dumps(err.to_dict()))

    finally:
        try:
            await rest.aclose()
        finally:
            if upstream is not None:
                await upstream.aclose()

        logger.info("SSE stream closed (completed=%s)", completed)


async def stream_response(
    providers: dict[str, Provider],
    targets: list[Target],
    req: ChatCompletionRequest,
    health,
    breaker_store=None,
) -> StreamingResponse:
    breakers = (
        CircuitBreakers(
            store=breaker_store,
            config=BreakerConfig.from_settings(),
        )
        if breaker_store is not None
        else None
    )

    async def open_stream(target: Target):
        """Open a provider stream and obtain its first chunk."""

        provider = providers[target.provider]

        async def provider_stream():
            """Track provider health for the entire stream lifecycle."""

            received = False

            async with health.track(target.provider):
                agen = provider.stream(
                    req.model_copy(update={"model": target.model})
                )

                try:
                    async for chunk in agen:
                        received = True
                        yield chunk

                    if not received:
                        raise ProviderError(
                            502,
                            "empty_response",
                            "Provider returned an empty stream",
                            retryable=False,
                            provider=target.provider,
                        )

                finally:
                    await agen.aclose()

        async def guarded_stream():
            """Hold the breaker permit for the full provider stream."""
            if breakers is None:
                source = provider_stream()
                try:
                    async for chunk in source:
                        yield chunk
                finally:
                    await source.aclose()
                return

            async with breakers.guard(target.provider):
                source = provider_stream()
                try:
                    async for chunk in source:
                        yield chunk
                finally:
                    # Async-generator closure does not close iterators used
                    # by `async for`; close the health-tracked source before
                    # the guard records or releases this permit.
                    await source.aclose()

        async def start():
            agen = guarded_stream()

            try:
                first = await agen.__anext__()
                return first, agen
            except BaseException:
                await agen.aclose()
                raise

        # call_with_fallback owns retries, and only calls this again when
        # opening the stream failed before its first chunk.
        return await start()

    async def attempt(target: Target):
        """Open one provider stream; the guard remains with its generator."""
        first, upstream = await open_stream(target)

        async def tracked_stream():
            """Forward chunks and explicitly close the guarded generator."""
            try:
                async for chunk in upstream:
                    yield chunk
            finally:
                await upstream.aclose()

        return first, tracked_stream(), upstream

    (first, rest, upstream), target, fallbacks = await call_with_fallback(
        targets,
        attempt,
        extra_fallback_codes=frozenset({
            "stream_truncated",
            "empty_response",
        }),
    )

    return StreamingResponse(
        sse_stream(first, rest, upstream),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Gateway-Provider": target.provider,
            "X-Gateway-Model": target.model,
            "X-Gateway-Fallbacks": str(fallbacks),
        },
    )
