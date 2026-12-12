from abc import ABC, abstractmethod
from typing import AsyncIterator

import httpx

from app.config import settings
from app.schemas import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
)

# Provider-side problems that justify trying another provider even though a
# retry would not help: our key for that provider is bad or missing.
FALLBACK_CODES = {"provider_auth_error", "missing_api_key"}

def make_timeout(read: float | None = None) -> httpx.Timeout:
    """Build an httpx timeout from settings.

    `read` overrides the read timeout (used for streaming). Note that httpx's
    read timeout limits each wait for data, not the total request time.
    """
    return httpx.Timeout(
        connect=settings.provider_connect_timeout,
        read=read if read is not None else settings.provider_read_timeout,
        write=settings.provider_write_timeout,
        pool=settings.provider_pool_timeout,
    )


def error_type(status_code: int, code: str) -> str:
    """Map a gateway error to an OpenAI-style error type."""
    if code == "provider_rate_limited":
        return "rate_limit_error"
    if code == "provider_timeout":
        return "timeout_error"
    if 400 <= status_code < 500:
        return "invalid_request_error"
    return "api_error"


class ProviderError(Exception):
    """Normalized error raised by every provider adapter.

    Adapters translate provider-specific failures into this one type so the
    retry, fallback and circuit-breaker logic can treat them uniformly.
    """

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        retryable: bool = False,
        provider: str | None = None,
        upstream_status: int | None = None,
        retry_after: float | None = None,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.retryable = retryable
        self.provider = provider
        self.upstream_status = upstream_status  # status the provider returned, if any
        self.retry_after = retry_after  # seconds the provider asked us to wait, if any
        self.attempts = 1  # set by the retry helper when it gives up

    @property
    def type(self) -> str:
        return error_type(self.status_code, self.code)
    @property
    def fallback_eligible(self) -> bool:
        """True if trying a different provider or model could help.

        Eligible: retryable errors (once retries are used up), an unusable
        provider (bad or missing key), and an upstream 404 (the provider no
        longer has that model). Client errors such as unsupported input or
        blocked prompts are not eligible: another provider would not fix them.
        """
        return (
            self.retryable
            or self.code in FALLBACK_CODES
            or self.upstream_status == 404
        )
        
    def to_dict(self) -> dict:
        """The standard error body sent to clients."""
        error = {"message": self.message, "type": self.type, "code": self.code}
        if self.provider:
            error["provider"] = self.provider
        return {"error": error}


def extract_error_message(resp: httpx.Response) -> str:
    """Pull a readable message out of a provider's error response."""
    try:
        body = resp.json()
        if isinstance(body, list):
            body = body[0]
        return str(body["error"]["message"])[:500]
    except Exception:
        return resp.text[:200] or "Unknown provider error"


def parse_retry_after(resp: httpx.Response) -> float | None:
    """Seconds from a Retry-After header. Only the numeric form is supported;
    the HTTP-date form is ignored."""
    value = resp.headers.get("retry-after")
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    return seconds if seconds >= 0 else None


def error_from_status(
    provider: str, status: int, message: str, retry_after: float | None = None
) -> ProviderError:
    """Normalize a provider's HTTP error status into a ProviderError."""
    if status in (401, 403):
        # Our provider key is bad. That is not the client's fault.
        err = ProviderError(502, "provider_auth_error", message, False, provider, status)
    elif status in (408, 504):
        err = ProviderError(504, "provider_timeout", message, True, provider, status)
    elif status == 429:
        err = ProviderError(429, "provider_rate_limited", message, True, provider, status)
    elif status >= 500:
        err = ProviderError(502, "provider_error", message, True, provider, status)
    else:
        # Other 4xx are client errors: retrying the same request cannot help.
        err = ProviderError(
            status, "provider_bad_request", message, False, provider, status
        )
    err.retry_after = retry_after
    return err


def error_from_response(provider: str, resp: httpx.Response) -> ProviderError:
    """Build a ProviderError from a failed provider response (status, message
    and Retry-After header)."""
    return error_from_status(
        provider, resp.status_code, extract_error_message(resp), parse_retry_after(resp)
    )


def error_from_httpx(provider: str, exc: httpx.RequestError) -> ProviderError:
    """Normalize a network-level failure (timeouts, connection errors)."""
    if isinstance(exc, httpx.TimeoutException):
        if isinstance(exc, httpx.ConnectTimeout):
            phase = "connecting to"
        elif isinstance(exc, httpx.ReadTimeout):
            phase = "waiting for a response from"
        elif isinstance(exc, httpx.WriteTimeout):
            phase = "sending the request to"
        else:  # PoolTimeout
            phase = "getting a connection for"
        return ProviderError(
            504, "provider_timeout", f"Timed out {phase} {provider}", True, provider
        )
    return ProviderError(
        502,
        "provider_unreachable",
        f"Could not reach {provider} ({type(exc).__name__})",
        True,
        provider,
    )


class Provider(ABC):
    """Interface every provider adapter (Groq, Gemini, ...) must implement."""

    name: str

    @abstractmethod
    async def chat(self, req: ChatCompletionRequest) -> ChatCompletionResponse:
        """Non-streaming call. Must return an OpenAI-format response."""

    @abstractmethod
    def stream(self, req: ChatCompletionRequest) -> AsyncIterator[ChatCompletionChunk]:
        """Streaming call. Implemented as an async generator that yields
        OpenAI-format chunks."""

    @abstractmethod
    async def health(self) -> bool:
        """Cheap check, used later by the status endpoint and circuit breaker."""