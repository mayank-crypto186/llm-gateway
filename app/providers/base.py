from abc import ABC, abstractmethod
from typing import AsyncIterator, Callable, Literal

import httpx
from httpx._decoders import LineDecoder, TextDecoder
from httpx._transports.default import map_httpcore_exceptions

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
    "provider_keys_unavailable",
}

# Failures that reflect provider health even though retrying them may not help.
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
        *,
        failure_scope: Literal["provider", "credential", "resource", "unconfirmed", "pool"] = "provider",
        pool_wait: Callable[[], float] | None = None,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.retryable = retryable
        self.provider = provider
        self.upstream_status = upstream_status
        self.retry_after = retry_after
        self.failure_scope = failure_scope
        self.pool_wait = pool_wait  # Live local observation, never retry guidance.
        self.attempts = 1
        self.retry_delay = 0.0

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
        """Whether this error reflects the provider's health.

        Retryable provider errors and the listed non-retryable provider
        failures count. Client errors, upstream 404s, missing keys, and
        circuit-open rejections do not.
        """
        if self.failure_scope != "provider" or self.upstream_status == 404:
            return False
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


async def iter_response_lines(resp: httpx.Response):
    """Yield decoded response lines and explicitly close the raw iterator.

    This intentionally relies on HTTPX 0.27.2 private internals: its public
    nested iterators do not explicitly close their child iterators on early
    termination, so the underlying iterator must be reached and closed here.
    Revalidate this implementation whenever HTTPX is upgraded.
    """
    content_decoder = resp._get_content_decoder()
    text_decoder = TextDecoder(encoding=resp.encoding or "utf-8")
    line_decoder = LineDecoder()
    resp.is_stream_consumed = True
    resp._num_bytes_downloaded = 0
    # AsyncClient.stream and AsyncHTTPTransport each add an async-generator
    # wrapper. Unwrap those adapters so the actual transport iterator can be
    # closed directly instead of leaving nested generators for finalization.
    stream = getattr(resp.stream, "_stream", resp.stream)
    stream = getattr(stream, "_httpcore_stream", stream)
    raw = stream.__aiter__()

    try:
        with map_httpcore_exceptions():
            async for raw_bytes in raw:
                resp._num_bytes_downloaded += len(raw_bytes)
                decoded = content_decoder.decode(raw_bytes)
                text = text_decoder.decode(decoded)
                for line in line_decoder.decode(text):
                    yield line

        decoded = content_decoder.flush()
        text = text_decoder.decode(decoded)
        for line in line_decoder.decode(text):
            yield line

        text = text_decoder.flush()
        for line in line_decoder.decode(text):
            yield line

        for line in line_decoder.flush():
            yield line
    finally:
        close = getattr(raw, "aclose", None)
        if close is not None:
            await close()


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
