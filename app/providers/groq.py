import httpx

from app.config import settings
from app.providers.base import Provider, ProviderError
from app.schemas import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
)

RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}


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
        # One shared client = connection reuse. Proper timeouts come in Week 2 Day 1.
        self.client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(30.0, connect=5.0)
        )

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    @staticmethod
    def _to_error(resp: httpx.Response) -> ProviderError:
        """Translate an HTTP error from the provider into the gateway's normalized error."""
        try:
            message = resp.json()["error"]["message"]
        except Exception:
            message = resp.text[:200] or "Unknown provider error"

        status = resp.status_code
        retryable = status in RETRYABLE_STATUS

        if status in (401, 403):
            # Our provider key is bad. That's not the client's fault.
            return ProviderError(502, "provider_auth_error", message, False)
        if status >= 500:
            return ProviderError(502, "provider_error", message, True)
        if status == 429:
            return ProviderError(429, "provider_rate_limited", message, True)
        return ProviderError(status, "provider_bad_request", message, retryable)

    async def chat(self, req: ChatCompletionRequest) -> ChatCompletionResponse:
        if not self.api_key:
            raise ProviderError(
                500, "missing_api_key", "GROQ_API_KEY is not set", False
            )

        payload = req.model_dump(exclude_none=True)
        payload["stream"] = False

        try:
            resp = await self.client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=self._headers(),
            )
        except httpx.TimeoutException as e:
            raise ProviderError(
                504, "provider_timeout", "Provider request timed out", True
            ) from e
        except httpx.RequestError as e:
            raise ProviderError(
                502, "provider_unreachable", f"Could not reach provider: {e}", True
            ) from e

        if resp.status_code != 200:
            raise self._to_error(resp)

        # OpenAI-compatible providers already return the OpenAI format;
        # extra fields are ignored by the Pydantic model.
        return ChatCompletionResponse.model_validate(resp.json())

    async def stream(self, req: ChatCompletionRequest):
        """Yield OpenAI-format chunks from an OpenAI-compatible streaming API."""
        if not self.api_key:
            raise ProviderError(
                500, "missing_api_key", "GROQ_API_KEY is not set", False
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
            ) as resp:
                if resp.status_code != 200:
                    await resp.aread()  # body is needed to build the error
                    raise self._to_error(resp)

                done = False
                async for line in resp.aiter_lines():
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        done = True
                        break
                    yield ChatCompletionChunk.model_validate_json(data)

                if not done:
                    raise ProviderError(
                        502,
                        "stream_truncated",
                        "Provider stream ended before completion",
                        False,
                    )
        except httpx.TimeoutException as e:
            raise ProviderError(
                504, "provider_timeout", "Provider stream timed out", True
            ) from e
        except httpx.RequestError as e:
            raise ProviderError(
                502, "provider_unreachable", f"Provider stream failed: {e}", True
            ) from e
        except ValueError as e:
            raise ProviderError(
                502, "invalid_stream_data", f"Unreadable stream data: {e}", False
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