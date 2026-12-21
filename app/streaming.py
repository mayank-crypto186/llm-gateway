import json
import logging
from dataclasses import dataclass
from typing import AsyncIterator

import anyio
from fastapi.responses import StreamingResponse
from starlette.types import Scope, Receive, Send

from app.breaker import BreakerConfig, CircuitBreakers
from app.config import settings
from app.providers.base import Provider, ProviderError
from app.resilience import call_with_fallback
from app.router import Target
from app.schemas import ChatCompletionChunk, ChatCompletionRequest, Usage
from app.tokens import provider_usage_reported


logger = logging.getLogger("uvicorn.error")
SETTLEMENT_TIMEOUT_S = 2.0


class ManagedStreamingResponse(StreamingResponse):
    def __init__(self, content, *, upstream, on_close=None, **kwargs):
        super().__init__(content, **kwargs)
        self.upstream = upstream
        self.on_close = on_close

    async def __call__(
        self, scope: Scope, receive: Receive, send: Send
    ) -> None:
        try:
            await super().__call__(scope, receive, send)

        finally:
            with anyio.CancelScope(shield=True):
                try:
                    try:
                        await self.body_iterator.aclose()

                    finally:
                        await self.upstream.aclose()

                finally:
                    if self.on_close is not None:
                        try:
                            await self.on_close()

                        except Exception:
                            logger.exception(
                                "stream usage close hook failed"
                            )


def sse(data: str) -> str:
    """Format one Server-Sent Event."""
    return f"data: {data}\n\n"


@dataclass(frozen=True)
class StreamSummary:
    """How a stream ended, for usage logging."""

    outcome: str
    chunks: int
    text: str
    usage: Usage | None
    error_code: str | None
    text_bytes: int | None = None
    text_truncated: bool = False


class StreamTextBuffer:
    """Retain at most limit bytes; count every generated UTF-8 byte.

    Once overflowed, release the buffered text and continue incrementing the
    byte count. Encoding in small slices also bounds temporary byte allocations.
    """

    def __init__(self, limit: int):
        if type(limit) is not int or limit <= 0:
            raise ValueError("stream text buffer limit must be positive")
        self.limit = limit
        self.text_bytes = 0
        self.text_truncated = False
        self._buffer = bytearray()

    @property
    def text(self) -> str:
        return self._buffer.decode("utf-8")

    def add(self, text: str) -> None:
        for offset in range(0, len(text), 16_384):
            part = text[offset:offset + 16_384].encode(
                "utf-8", errors="replace"
            )
            self.text_bytes += len(part)
            if self.text_truncated:
                continue
            if self.text_bytes > self.limit:
                self._buffer.clear()
                self.text_truncated = True
            else:
                self._buffer.extend(part)

    def add_chunk(self, chunk: ChatCompletionChunk) -> None:
        for choice in chunk.choices:
            self.add(choice.delta.content or "")

    def summary(self, *, outcome, chunks, usage, error_code) -> StreamSummary:
        return StreamSummary(
            outcome=outcome,
            chunks=chunks,
            text=self.text,
            usage=usage,
            error_code=error_code,
            text_bytes=self.text_bytes,
            text_truncated=self.text_truncated,
        )


def _chunk_json(chunk: ChatCompletionChunk) -> str:
    """Exclude internal usage metadata from client-facing chunks."""
    return chunk.model_dump_json(
        exclude_none=True,
        exclude={"usage"},
    )


async def sse_stream(
    first: ChatCompletionChunk,
    rest: AsyncIterator[ChatCompletionChunk],
    upstream=None,
    usage_hook=None,
):
    """Send chunks, settle usage and close the upstream stream.

    Successful streams end with [DONE].
    Failed streams emit one structured error event without [DONE].
    Client disconnections close the upstream without additional events.
    """

    outcome = "disconnected"
    chunks = 0

    text_buffer = (
        StreamTextBuffer(settings.usage_log_stream_buffer_bytes)
        if usage_hook is not None
        else None
    )
    provider_usage: Usage | None = None
    error_code: str | None = None

    try:
        if provider_usage_reported(first.usage):
            provider_usage = first.usage

        if first.choices:
            chunks += 1

            if text_buffer is not None:
                text_buffer.add_chunk(first)

            yield sse(_chunk_json(first))

        async for chunk in rest:
            if provider_usage_reported(chunk.usage):
                provider_usage = chunk.usage

            # Usage-only chunks are internal accounting metadata.
            if not chunk.choices:
                continue

            chunks += 1

            if text_buffer is not None:
                text_buffer.add_chunk(chunk)

            yield sse(_chunk_json(chunk))

        yield sse("[DONE]")

        outcome = "completed"

    except ProviderError as err:
        outcome = "error"
        error_code = err.code

        logger.warning(
            "stream_failed provider=%s code=%s chunks=%d",
            err.provider,
            err.code,
            chunks,
        )

        yield sse(json.dumps(err.to_dict()))

    except Exception:
        outcome = "error"
        error_code = "stream_internal_error"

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
        if usage_hook is not None:
            try:
                usage_hook(
                    text_buffer.summary(
                        outcome=outcome,
                        chunks=chunks,
                        usage=provider_usage,
                        error_code=error_code,
                    )
                )

            except Exception:
                logger.exception(
                    "stream usage hook failed"
                )

        with anyio.CancelScope(shield=True):
            try:
                await rest.aclose()

            finally:
                if upstream is not None:
                    await upstream.aclose()

        logger.info(
            "SSE stream closed "
            "(completed=%s, outcome=%s, chunks=%d)",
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
    usage_hook=None,
    settle_cost=None,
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
        """Open a provider stream and obtain its first client-facing chunk."""

        provider = providers[target.provider]

        async def provider_stream():
            """Track provider health for the entire stream lifecycle."""

            received = False
            pending_usage: Usage | None = None

            async with health.track(target.provider):
                agen = provider.stream(
                    req.model_copy(
                        update={"model": target.model}
                    )
                )

                try:
                    async for chunk in agen:
                        if not received:
                            # SSE hides empty-choice metadata frames. Do not
                            # let one commit the response before a real chunk
                            # arrives, or bypass empty-stream fallback.
                            if not chunk.choices:
                                if provider_usage_reported(chunk.usage):
                                    pending_usage = chunk.usage
                                continue

                            # Carry the latest valid prefetch metadata into
                            # accounting without exposing it in the SSE body.
                            # Usage on this newer chunk takes priority.
                            if (
                                pending_usage is not None
                                and not provider_usage_reported(chunk.usage)
                            ):
                                chunk = chunk.model_copy(update={"usage": pending_usage})
                            pending_usage = None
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

    (first, rest, upstream), target, fallbacks = (
        await call_with_fallback(
            targets,
            attempt,
            extra_fallback_codes=frozenset({
                "stream_truncated",
                "empty_response",
            }),
        )
    )

    usage_reported = False
    stream_cost = None

    def stream_usage_hook(summary: StreamSummary):
        """Settle usage once using the actual serving target."""

        nonlocal usage_reported, stream_cost

        if usage_hook is None or usage_reported:
            return

        usage_reported = True

        stream_cost = usage_hook(
            target,
            fallbacks,
            summary,
        )

    def report_unstarted_stream():
        """Handle disconnection before the SSE generator starts."""

        if usage_hook is None or usage_reported:
            return

        # The upstream first chunk has already been fetched, even though
        # no client-facing chunk was sent. Account for it as partial usage.
        text_buffer = StreamTextBuffer(settings.usage_log_stream_buffer_bytes)
        text_buffer.add_chunk(first)
        stream_usage_hook(
            text_buffer.summary(
                outcome="disconnected",
                chunks=0,
                usage=first.usage,
                error_code=None,
            )
        )

    async def finish_accounting():
        # Runs under the response's cancellation shield after upstream cleanup.
        # The synchronous hook has already queued the PostgreSQL record.
        report_unstarted_stream()
        if settle_cost is not None and stream_cost is not None:
            with anyio.move_on_after(SETTLEMENT_TIMEOUT_S) as deadline:
                await settle_cost(stream_cost)
            if deadline.cancel_called:
                logging.getLogger("gateway.budget").error(
                    "Stream settlement deadline exceeded; no retry",
                    extra={"streamed": True, "failure_category": "timeout",
                           "settlement_confirmed": False, "retry_attempted": False},
                )

    return ManagedStreamingResponse(
        sse_stream(
            first,
            rest,
            upstream,
            usage_hook=(
                stream_usage_hook
                if usage_hook is not None
                else None
            ),
        ),
        upstream=upstream,
        on_close=(
            finish_accounting
            if usage_hook is not None
            else None
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "X-Gateway-Provider": target.provider,
            "X-Gateway-Model": target.model,
            "X-Gateway-Fallbacks": str(fallbacks),
        },
    )
