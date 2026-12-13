
from abc import ABC, abstractmethod
from typing import AsyncIterator

import httpx

from app.config import settings
from app.schemas import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
)

# Provider-side failures that justify trying another target
# even when retrying the same target would not help.
FALLBACK_CODES = {
    "provider_auth_error",
    "missing_api_key",
    "provider_circuit_open",
}

# Failures that reflect a provider's health even though retrying them would not help.
PROVIDER_FAILURE_CODES = {
    "provider_auth_error",
    "stream_truncated",
    "empty_response",
    "invalid_stream_data",
}


def make_timeout(read: float | None = None) -> httpx.Timeout:
    """Build an httpx timeout from settings.

    `read` overrides the read timeout (used for streaming).
    Note that httpx's read timeout limits each wait for data,
    not the total request time.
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
        self.upstream_status = upstream_status
        self.retry_after = retry_after
        self.attempts = 1

    @property
    def type(self) -> str:
        return error_type(self.status_code, self.code)

    @property
    def fallback_eligible(self) -> bool:
        """True if trying a different provider or model could help.

        Eligible by default: retryable errors, bad or missing provider
        keys, upstream 404 errors, and open provider circuits.

        Empty and truncated streams are handled separately during
        streaming initialization through extra_fallback_codes.

        Client errors are not eligible.
        """
        return (
            self.retryable
            or self.code in FALLBACK_CODES
            or self.upstream_status == 404
        )

    @property
    def counts_against_provider(self) -> bool:
        """True if this error reflects the provider's health.

        Used by the circuit breaker, and by the health tracker so both agree.
        Retryable errors (429, 5xx, timeouts, unreachable) and a few output
        failures count. Client errors (unsupported input, blocked prompts,
        other 4xx), an upstream 404 (model-specific), a missing key and an open
        circuit do not.
        """
        return self.retryable or self.code in PROVIDER_FAILURE_CODES

    def to_dict(self) -> dict:
        """The standard error body sent to clients."""
        error = {
            "message": self.message,
            "type": self.type,
            "code": self.code,
        }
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
    """Seconds from a Retry-After header.

    Only the numeric form is supported;
    the HTTP-date form is ignored.
    """
    value = resp.headers.get("retry-after")
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        return None
    return seconds if seconds >= 0 else None


def error_from_status(
    provider: str,
    status: int,
    message: str,
    retry_after: float | None = None,
) -> ProviderError:
    """Normalize a provider's HTTP error status into a ProviderError."""
    if status in (401, 403):
        err = ProviderError(
            502, "provider_auth_error", message,
            False, provider, status
        )
    elif status in (408, 504):
        err = ProviderError(
            504, "provider_timeout", message,
            True, provider, status
        )
    elif status == 429:
        err = ProviderError(
            429, "provider_rate_limited", message,
            True, provider, status
        )
    elif status >= 500:
        err = ProviderError(
            502, "provider_error", message,
            True, provider, status
        )
    else:
        err = ProviderError(
            status, "provider_bad_request", message,
            False, provider, status
        )

    err.retry_after = retry_after
    return err


def error_from_response(
    provider: str, resp: httpx.Response
) -> ProviderError:
    """Build a ProviderError from a failed provider response."""
    return error_from_status(
        provider,
        resp.status_code,
        extract_error_message(resp),
        parse_retry_after(resp),
    )


def error_from_httpx(
    provider: str, exc: httpx.RequestError
) -> ProviderError:
    """Normalize a network-level failure."""
    if isinstance(exc, httpx.TimeoutException):
        if isinstance(exc, httpx.ConnectTimeout):
            phase = "connecting to"
        elif isinstance(exc, httpx.ReadTimeout):
            phase = "waiting for a response from"
        elif isinstance(exc, httpx.WriteTimeout):
            phase = "sending the request to"
        else:
            phase = "getting a connection for"

        return ProviderError(
            504,
            "provider_timeout",
            f"Timed out {phase} {provider}",
            True,
            provider,
        )

    return ProviderError(
        502,
        "provider_unreachable",
        f"Could not reach {provider} ({type(exc).__name__})",
        True,
        provider,
    )


class Provider(ABC):
    """Interface every provider adapter must implement."""

    name: str

    @abstractmethod
    async def chat(
        self, req: ChatCompletionRequest
    ) -> ChatCompletionResponse:
        """Non-streaming call. Must return an OpenAI-format response."""

    @abstractmethod
    def stream(
        self, req: ChatCompletionRequest
    ) -> AsyncIterator[ChatCompletionChunk]:
        """Streaming call yielding OpenAI-format chunks."""

    @abstractmethod
    async def health(self) -> bool:
        """Cheap check for the status endpoint and circuit breaker."""
