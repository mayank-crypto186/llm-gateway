
import asyncio
import json
import logging
from typing import AsyncIterator

from fastapi.responses import StreamingResponse

from app.config import settings
from app.providers.base import Provider, ProviderError
from app.resilience import call_with_fallback, call_with_retries
from app.router import Target
from app.schemas import ChatCompletionChunk, ChatCompletionRequest

logger = logging.getLogger("uvicorn.error")


def sse(data: str) -> str:
    """Format one Server-Sent Event."""
    return f"data: {data}\n\n"


def should_record_breaker_failure(err: ProviderError) -> bool:
    """Decide whether a provider error should count toward opening the breaker."""
    return (
        err.code != "circuit_breaker_open"
        and (
            err.retryable
            or err.code in {
                "provider_auth_error",
                "missing_api_key",
                "stream_truncated",
                "empty_response",
            }
            or err.upstream_status is not None
        )
    )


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

        async def start():
            agen = provider_stream()

            try:
                first = await agen.__anext__()
                return first, agen
            except BaseException:
                await agen.aclose()
                raise

        return await call_with_retries(
            start,
            provider=target.provider,
        )

    async def attempt(target: Target):
        """Check breaker permission before opening a provider stream."""

        if breaker_store is not None:
            decision = await breaker_store.allow(
                target.provider,
                cooldown_s=settings.breaker_cooldown_seconds,
                max_probes=settings.breaker_max_probes,
            )

            if not decision.allowed:
                raise ProviderError(
                    503,
                    "circuit_breaker_open",
                    f"Circuit breaker is {decision.state} for provider {target.provider}",
                    retryable=False,
                    provider=target.provider,
                )

        try:
            first, upstream = await open_stream(target)

        except ProviderError as err:
            if (
                breaker_store is not None
                and should_record_breaker_failure(err)
            ):
                await breaker_store.record_failure(
                    target.provider,
                    threshold=settings.breaker_failure_threshold,
                )
            raise

        except Exception:
            if breaker_store is not None:
                await breaker_store.record_failure(
                    target.provider,
                    threshold=settings.breaker_failure_threshold,
                )
            raise

        async def tracked_stream():
            """Track breaker state until the complete stream finishes."""

            completed = False

            try:
                async for chunk in upstream:
                    yield chunk

                completed = True

            except (asyncio.CancelledError, GeneratorExit):
                raise

            except ProviderError as err:
                if (
                    breaker_store is not None
                    and should_record_breaker_failure(err)
                ):
                    await breaker_store.record_failure(
                        target.provider,
                        threshold=settings.breaker_failure_threshold,
                    )
                raise

            except Exception:
                if breaker_store is not None:
                    await breaker_store.record_failure(
                        target.provider,
                        threshold=settings.breaker_failure_threshold,
                    )
                raise

            finally:
                await upstream.aclose()

                if completed and breaker_store is not None:
                    await breaker_store.record_success(target.provider)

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
