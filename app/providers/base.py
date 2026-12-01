from abc import ABC, abstractmethod
from typing import AsyncIterator

from app.schemas import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
)


class ProviderError(Exception):
    """Normalized error raised by every provider adapter.

    Adapters translate provider-specific failures into this one type so the
    retry, fallback and circuit-breaker logic (Week 2) can treat them uniformly.
    """

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        retryable: bool = False,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.retryable = retryable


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