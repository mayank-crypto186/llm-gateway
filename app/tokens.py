"""Token counting.

Prefer complete provider usage. Estimate both components if the billable
breakdown is missing or inconsistent.

Estimates use tiktoken (OpenAI's tokenizer), which is an approximation for other
providers' models, so estimated numbers are labelled source="estimated". The
tiktoken vocabulary is downloaded on first use and the download has no timeout, so
it is loaded in a background thread at startup. Until it is ready (or if it
fails), a character heuristic is used. A request never waits for it.
"""

import logging
import math
import threading
from dataclasses import dataclass
from typing import Literal

from app.config import settings
from app.schemas import (
    ChatCompletionResponse,
    PromptTokensDetails,
    Usage,
)

logger = logging.getLogger("gateway.usage")

# OpenAI chat-format overhead (from OpenAI's token-counting guidance):
# every message costs a few tokens beyond its text, and the reply is primed.
TOKENS_PER_MESSAGE = 3
TOKENS_PER_NAME = 1
REPLY_PRIMING_TOKENS = 3


# ---------- the encoder (loaded in the background) ----------
_encoder = None
_state = "unloaded"  # unloaded | loading | ready | failed
_lock = threading.Lock()


def _get_encoder():
    """The loaded tiktoken encoder, or None (not loaded yet, disabled or unavailable)."""
    return _encoder


def _load(name: str) -> None:
    global _encoder, _state
    try:
        import tiktoken

        encoder = tiktoken.get_encoding(name)
    except Exception as exc:  # unknown name, no network, tiktoken not installed
        with _lock:
            _state = "failed"
        logger.warning(
            "token counting: tiktoken encoding %r unavailable (%s); using the character heuristic",
            name,
            type(exc).__name__,
        )
        return
    with _lock:
        _encoder = encoder
        _state = "ready"
    logger.info("token counting: tiktoken encoding %r ready", name)


def start_encoder_loading() -> None:
    """Begin loading the encoder in a background thread. Never blocks."""
    global _state
    name = settings.token_encoding
    if not name:
        logger.info("token counting: tiktoken disabled; using the character heuristic")
        return
    with _lock:
        if _state in ("loading", "ready"):
            return
        _state = "loading"
    threading.Thread(target=_load, args=(name,), name="tiktoken-loader", daemon=True).start()


def encoder_status() -> str:
    """disabled | unloaded | loading | ready | failed"""
    return "disabled" if not settings.token_encoding else _state


def _reset_for_tests() -> None:
    global _encoder, _state
    with _lock:
        _encoder = None
        _state = "unloaded"


# ---------- counting ----------
def heuristic_token_count(text: str) -> int:
    """Rough estimate: about 4 UTF-8 bytes per token."""
    if not text:
        return 0
    return math.ceil(len(text.encode("utf-8")) / 4)


def count_text_tokens(text: str | None) -> int:
    if not text:
        return 0
    encoder = _get_encoder()
    if encoder is not None:
        try:
            # disallowed_special=() so text that happens to contain a special
            # token string (like "<|endoftext|>") is counted instead of raising.
            return len(encoder.encode(text, disallowed_special=()))
        except Exception:
            pass  # fall through to the heuristic
    return heuristic_token_count(text)


def _field(message, key: str):
    if isinstance(message, dict):
        return message.get(key)
    return getattr(message, key, None)


def _content_text(content) -> str:
    """Text of a message's content: a string, or the text parts of a list."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = [
            part["text"]
            for part in content
            if isinstance(part, dict)
            and part.get("type") == "text"
            and isinstance(part.get("text"), str)
        ]
        return "\n".join(texts)  # non-text parts (images) can't be estimated
    return ""


def estimate_prompt_tokens(messages) -> int:
    """Estimate the tokens a chat prompt uses, including the chat-format overhead."""
    total = 0
    for message in messages:
        total += TOKENS_PER_MESSAGE
        total += count_text_tokens(_field(message, "role"))
        total += count_text_tokens(_content_text(_field(message, "content")))
        name = _field(message, "name")
        if name:
            total += count_text_tokens(name) + TOKENS_PER_NAME
    return total + REPLY_PRIMING_TOKENS


# ---------- usage ----------
@dataclass(frozen=True)
class TokenUsage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    source: Literal["provider", "estimated"]
    cached_tokens: int | None = None

    def to_usage(self) -> Usage:
        details = None

        if self.cached_tokens is not None:
            details = PromptTokensDetails(
                cached_tokens=self.cached_tokens
            )

        return Usage(
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            total_tokens=self.total_tokens,
            prompt_tokens_details=details,
        )


def provider_usage_reported(usage: Usage | None) -> bool:
    """Require explicit billable components. Schema defaults can hide omissions."""
    if usage is None or not {"prompt_tokens", "completion_tokens"} <= usage.model_fields_set:
        return False
    total = usage.prompt_tokens + usage.completion_tokens
    return total > 0 and ("total_tokens" not in usage.model_fields_set or usage.total_tokens == total)


def completion_text(response: ChatCompletionResponse) -> str:
    return "".join((choice.message.content or "") for choice in response.choices)


def resolve_usage(
    provider_usage: Usage | None,
    messages,
    completion: str,
    *,
    completion_bytes: int | None = None,
) -> TokenUsage:
    """Settle reported usage or estimate from text/full-stream bytes.

    completion_bytes is supplied only if a streaming text buffer overflowed.
    The byte heuristic counts the entire response, not just the retained prefix.
    Complete provider usage always takes priority.
    """

    if provider_usage_reported(provider_usage):
        prompt = provider_usage.prompt_tokens
        completion_tokens = provider_usage.completion_tokens
        total = provider_usage.total_tokens or (
            prompt + completion_tokens
        )

        details = provider_usage.prompt_tokens_details

        cached_tokens = (
            details.cached_tokens
            if details is not None
            else None
        )

        return TokenUsage(
            prompt,
            completion_tokens,
            total,
            "provider",
            cached_tokens=cached_tokens,
        )

    prompt = estimate_prompt_tokens(messages)
    if completion_bytes is None:
        completion_tokens = count_text_tokens(completion)
    else:
        if type(completion_bytes) is not int or completion_bytes < 0:
            raise ValueError("completion_bytes must be a nonnegative integer")
        completion_tokens = (completion_bytes + 3) // 4

    return TokenUsage(
        prompt,
        completion_tokens,
        prompt + completion_tokens,
        "estimated",
    )


def apply_usage(
    messages,
    response: ChatCompletionResponse,
    provider: str,
    model: str,
) -> TokenUsage:

    usage = resolve_usage(
        response.usage,
        messages,
        completion_text(response),
    )

    response.usage = usage.to_usage()

    logger.info(
        "usage",
        extra={
            "provider": provider,
            "model": model,
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens,
            "cached_tokens": usage.cached_tokens,
            "source": usage.source,
        },
    )

    return usage
