import json
import logging
from typing import AsyncIterator

import anyio
from fastapi.responses import StreamingResponse
from starlette.types import Scope, Receive, Send

from app.breaker import BreakerConfig, CircuitBreakers
from app.providers.base import Provider, ProviderError
from app.resilience import call_with_fallback
from app.router import Target
from app.schemas import ChatCompletionChunk, ChatCompletionRequest

logger = logging.getLogger("uvicorn.error")


class ManagedStreamingResponse(StreamingResponse):
    def __init__(self, content, *, upstream, **kwargs):
        super().__init__(content, **kwargs)
        self.upstream = upstream

    async def __call__(
        self, scope: Scope, receive: Receive, send: Send
    ) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    await self.body_iterator.aclose()
                finally:
                    await self.upstream.aclose()


def sse(data: str) -> str:
    """Format one Server-Sent Event."""
    return f"data: {data}\n\n"


async def sse_stream(
    first: ChatCompletionChunk,
    rest: AsyncIterator[ChatCompletionChunk],
    upstream=None,
):
    """Send chunks and close the upstream stream.

    Exactly one of these ends the stream:
    - success: all chunks, then `data: [DONE]`
    - failure: one SSE error event and no `[DONE]`
    - client disconnect: nothing more is sent

    Close the remaining iterator and guarded upstream stream
    using cancellation-shielded cleanup.
    """
    outcome = "disconnected"
    chunks = 0

    try:
        chunks += 1
        yield sse(first.model_dump_json(exclude_none=True))

        async for chunk in rest:
            chunks += 1
            yield sse(chunk.model_dump_json(exclude_none=True))

        yield sse("[DONE]")
        outcome = "completed"

    except ProviderError as err:
        outcome = "error"

        logger.warning(
            "stream_failed provider=%s code=%s chunks=%d",
            err.provider,
            err.code,
            chunks,
        )

        yield sse(json.dumps(err.to_dict()))

    except Exception:
        outcome = "error"

        logger.exception(
            "stream_failed provider=unknown "
            "code=stream_internal_error chunks=%d",
            chunks,
        )

        internal = ProviderError(
            500,
            "stream_internal_error",
            "Internal error while streaming the response",
            False,
        )

        yield sse(json.dumps(internal.to_dict()))

    finally:
        with anyio.CancelScope(shield=True):
            try:
                await rest.aclose()
            finally:
                if upstream is not None:
                    await upstream.aclose()

        logger.info(
            "SSE stream closed (completed=%s, outcome=%s, chunks=%d)",
            outcome == "completed",
            outcome,
            chunks,
        )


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
                    await source.aclose()

        async def start():
            agen = guarded_stream()

            try:
                first = await agen.__anext__()
                return first, agen

            except BaseException:
                await agen.aclose()
                raise

        return await start()

    async def attempt(target: Target):
        """Open one provider stream; retain its breaker guard."""

        first, upstream = await open_stream(target)

        async def tracked_stream():
            """Forward chunks and close the guarded generator."""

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

    return ManagedStreamingResponse(
        sse_stream(first, rest, upstream),
        upstream=upstream,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Gateway-Provider": target.provider,
            "X-Gateway-Model": target.model,
            "X-Gateway-Fallbacks": str(fallbacks),
        },
    )