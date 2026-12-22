import json
import logging

import httpx
from pydantic import ValidationError

from app.config import settings
from app.providers.base import (
    Provider,
    ProviderError,
    error_from_httpx,
    error_from_response,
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


class GroqProvider(Provider):
    name = "groq"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        client: httpx.AsyncClient | None = None,
    ):
        self.api_key = api_key or settings.groq_api_key
        self.base_url = (base_url or settings.groq_base_url).rstrip("/")
        # One shared client = connection reuse. Timeouts come from settings.
        self.client = client or httpx.AsyncClient(timeout=make_timeout())

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    async def chat(self, req: ChatCompletionRequest) -> ChatCompletionResponse:
        if not self.api_key:
            raise ProviderError(
                500, "missing_api_key", "GROQ_API_KEY is not set", False, self.name
            )

        payload = req.model_dump(exclude_none=True)
        payload["stream"] = False

        try:
            resp = await self.client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=self._headers(),
            )
        except httpx.RequestError as e:
            raise error_from_httpx(self.name, e) from e

        if resp.status_code != 200:
            raise error_from_response(self.name, resp)

        # OpenAI-compatible providers already return the OpenAI format;
        # extra fields are ignored by the Pydantic model.
        try:
            return ChatCompletionResponse.model_validate(resp.json())
        except (ValidationError, ValueError) as exc:
            raise ProviderError(
                502,
                "provider_error",
                "Groq returned an invalid completion response",
                False,
                provider=self.name,
            ) from exc

    async def stream(self, req: ChatCompletionRequest):
        """Yield OpenAI-format chunks from an OpenAI-compatible streaming API."""
        if not self.api_key:
            raise ProviderError(
                500, "missing_api_key", "GROQ_API_KEY is not set", False, self.name
            )

        payload = req.model_dump(exclude_none=True)
        payload["stream"] = True

        try:
            # `async with` guarantees the upstream connection is closed when
            # this generator finishes, fails, or is closed by a disconnect.
            async with self.client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=self._headers(),
                timeout=make_timeout(settings.provider_stream_read_timeout),
            ) as resp:
                if resp.status_code != 200:
                    await resp.aread()  # body is needed to build the error
                    raise error_from_response(self.name, resp)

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
        except httpx.RequestError as e:
            raise error_from_httpx(self.name, e) from e
        except ValueError as e:
            raise ProviderError(
                502,
                "invalid_stream_data",
                "Unreadable stream data",
                False,
                self.name,
            ) from e

    async def health(self) -> bool:
        try:
            resp = await self.client.get(
                f"{self.base_url}/models", headers=self._headers(), timeout=5.0
            )
            return resp.status_code == 200
        except httpx.RequestError:
            return False

    async def aclose(self) -> None:
        await self.client.aclose()
