import asyncio
import json
import logging

import httpx
from pydantic import ValidationError

from app.config import settings
from app.provider_keys import KeyLease, KeyPool
from app.providers.pooled import PooledProvider
from app.providers.base import (
    ProviderError,
    error_from_httpx,
    iter_response_lines,
    make_timeout,
)
from app.schemas import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    Usage,
)
from app.tokens import provider_usage_reported


def _cancellation_count() -> int:
    task = asyncio.current_task()
    return task.cancelling() if task is not None else 0


def _restore_cancellation(before: int) -> None:
    # Transport cleanup can replace CancelledError. Only a new request on
    # this task counts, not a cancelled child or an earlier handled cancel.
    if _cancellation_count() > before:
        raise asyncio.CancelledError from None


def _stream_chunk(data: str) -> ChatCompletionChunk:
    event = json.loads(data)
    chunk = ChatCompletionChunk.model_validate(event)
    extra = event.get("x_groq")
    if not isinstance(extra, dict) or extra.get("usage") is None:
        return chunk

    try:
        nested = Usage.model_validate(extra["usage"])
    except ValidationError:
        # Optional metadata must not invalidate an otherwise valid chunk.
        logging.getLogger(__name__).warning("Ignoring malformed nested Groq usage")
        return chunk
    if not provider_usage_reported(nested):
        return chunk
    # The standard representation wins when both are complete. Never sum them.
    top = chunk.usage
    if not provider_usage_reported(top):
        chunk.usage = nested
    elif (top.prompt_tokens, top.completion_tokens) != (nested.prompt_tokens, nested.completion_tokens):
        logging.getLogger(__name__).warning("Conflicting Groq usage; using top-level usage")
    elif nested.prompt_tokens_details and nested.prompt_tokens_details.cached_tokens is not None:
        if top.prompt_tokens_details is None or top.prompt_tokens_details.cached_tokens is None:
            top.prompt_tokens_details = nested.prompt_tokens_details
        elif top.prompt_tokens_details != nested.prompt_tokens_details:
            logging.getLogger(__name__).warning("Conflicting Groq cached usage; using top-level usage")
    return chunk


class GroqProvider(PooledProvider):
    name = "groq"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        client: httpx.AsyncClient | None = None,
        *, key_pool: KeyPool | None = None,
    ):
        super().__init__(api_key, key_pool)
        self.base_url = (base_url or settings.groq_base_url).rstrip("/")
        # One shared client = connection reuse. Timeouts come from settings.
        self.client = client or httpx.AsyncClient(timeout=make_timeout())

    def _headers(self, secret: str) -> dict:
        return {
            "Authorization": f"Bearer {secret}",
            "Content-Type": "application/json",
        }

    async def _check_response(self, lease: KeyLease, resp: httpx.Response) -> None:
        if resp.status_code != 403:
            return await super()._check_response(lease, resp)

        # Groq documents model blocks at /docs/model-permissions. A 403
        # alone establishes neither invalid credentials nor a provider outage.
        err = self._to_error(resp)
        err.failure_scope = "unconfirmed"
        before = _cancellation_count()
        try:
            if resp.headers.get("content-type", "").partition(";")[0].strip().lower() != "application/json":
                raise err
            await resp.aread()
        except (ConnectionResetError, httpx.RequestError):
            _restore_cancellation(before)
            raise err from None
        finally:
            # HTTPX marks the response closed before awaiting transport cleanup.
            # Close here so context exit cannot replace a known 403 or cancellation.
            try:
                closing = _cancellation_count()
                await resp.aclose()
            except (httpx.HTTPError, ConnectionResetError):
                _restore_cancellation(closing)
                logging.getLogger(__name__).warning("Groq 403 response cleanup failed")

        try:
            body = resp.json()
        except (ValueError, RecursionError):
            raise err from None
        detail = body.get("error") if isinstance(body, dict) else None
        if (isinstance(detail, dict) and detail.get("type") == "permissions_error"
                and detail.get("code") in ("model_permission_blocked_org", "model_permission_blocked_project")):
            err.failure_scope = "resource"
        raise err

    async def chat(self, req: ChatCompletionRequest) -> ChatCompletionResponse:
        if self.key_pool is None:
            raise ProviderError(
                500, "missing_api_key", "GROQ_API_KEY is not set", False, self.name
            )

        payload = req.model_dump(exclude_none=True)
        payload["stream"] = False

        before = _cancellation_count()
        try:
            resp = await self._post(f"{self.base_url}/chat/completions", payload)
        except ConnectionResetError:
            _restore_cancellation(before)
            raise error_from_httpx(self.name, httpx.ReadError("Connection reset")) from None
        except httpx.RequestError as e:
            _restore_cancellation(before)
            raise error_from_httpx(self.name, e) from None

        try:
            return ChatCompletionResponse.model_validate(resp.json())
        except (ValidationError, ValueError):
            raise ProviderError(
                502,
                "provider_error",
                "Groq returned an invalid completion response",
                False,
                provider=self.name,
            ) from None

    async def stream(self, req: ChatCompletionRequest):
        """Yield OpenAI-format chunks from an OpenAI-compatible streaming API."""
        if self.key_pool is None:
            raise ProviderError(
                500, "missing_api_key", "GROQ_API_KEY is not set", False, self.name
            )

        payload = req.model_dump(exclude_none=True)
        payload["stream"] = True

        before = _cancellation_count()
        try:
            # `async with` guarantees the upstream connection is closed when
            # this generator finishes, fails, or is closed by a disconnect.
            async with self._lease() as lease, self.client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=self._headers(lease.key.secret),
                timeout=make_timeout(settings.provider_stream_read_timeout),
            ) as resp:
                await self._check_response(lease, resp)

                done = False
                lines = iter_response_lines(resp)
                try:
                    async for line in lines:
                        line = line.strip()
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            done = True
                            break
                        yield _stream_chunk(data)
                        # The consumer after prefetch may run in a different task.
                        before = _cancellation_count()
                finally:
                    await lines.aclose()

                if not done:
                    raise ProviderError(
                        502,
                        "stream_truncated",
                        "Provider stream ended before completion",
                        False,
                        self.name,
                    )
        except ConnectionResetError:
            _restore_cancellation(before)
            raise error_from_httpx(self.name, httpx.ReadError("Connection reset")) from None
        except httpx.RequestError as e:
            _restore_cancellation(before)
            raise error_from_httpx(self.name, e) from None
        except ValueError:
            raise ProviderError(
                502,
                "invalid_stream_data",
                "Unreadable stream data",
                False,
                self.name,
            ) from None
