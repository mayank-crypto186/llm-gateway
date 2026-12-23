"""Exact-match response cache (Redis).

Non-streaming chat requests that send a low temperature are answered from Redis when an
identical request was answered before. "Identical" is exact: the same client-visible
model, messages, sampling parameters and cache scope, hashed with SHA-256. (Fuzzy matching
is the semantic cache's job.)

Rules that keep it safe:
- only successful, complete answers (finish_reason "stop", non-empty) are stored
- by default entries are private to the key that asked (CACHE_SCOPE=key)
- the prompt is never stored, only its hash; the value holds the model's answer
- Redis problems never fail or slow a request: every call has a short timeout, and after
  a failure the cache steps aside for a while instead of taxing each request
"""

import asyncio
import hashlib
import json
import logging
import time
import uuid
from dataclasses import dataclass
from decimal import Decimal

from app.config import settings
from app.pricing import format_usd
from app.schemas import ChatCompletionRequest, ChatCompletionResponse
from app.tokens import TokenUsage
from app.usage_log import build_record, submit

logger = logging.getLogger("gateway.cache")

KEY_PREFIX = "cache:exact:"
KEY_VERSION = 1  # included in the hash: bump it to invalidate every cached entry
ENTRY_VERSION = 1  # the stored format: entries of another version read as a miss
REDIS_STATE_ATTR = "redis"  # app.state attribute holding the shared Redis client; None -> own client
WARNING_INTERVAL = 30.0  # seconds between repeated cache warnings


# ---------- the key ----------
def normalize_request(req: ChatCompletionRequest, scope: str) -> dict:
    """Everything that can change the answer, and nothing else (`user` and `stream` are left out)."""
    messages = []
    for message in req.messages:
        item = {"role": message.role, "content": message.content}
        if message.name:
            item["name"] = message.name
        messages.append(item)
    stop = req.stop
    if isinstance(stop, str):
        stop = [stop]
    elif stop is not None:
        stop = sorted(stop) or None  # order does not matter; an empty list means no stop
    params = {
        "temperature": req.temperature,
        "top_p": req.top_p,
        "max_tokens": req.max_tokens,
        "stop": stop,
        "n": req.n,
    }
    return {
        "v": KEY_VERSION,
        "scope": scope,
        "model": req.model,
        "messages": messages,
        "params": {name: value for name, value in params.items() if value is not None},
    }


def canonical_json(value) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def cache_key(req: ChatCompletionRequest, scope: str) -> str:
    """64 hex characters. Raises ValueError or TypeError for a request that cannot be hashed."""
    return hashlib.sha256(canonical_json(normalize_request(req, scope))).hexdigest()


# ---------- what may be cached ----------
def ineligible_reason(req: ChatCompletionRequest, max_temperature: float) -> str | None:
    """Why a request is not cached, or None if it is. Sampling at a higher temperature is
    random, so repeating it should not return the same answer."""
    if req.stream:
        return "streaming"
    if req.temperature is None:
        return "no_temperature"  # the provider's default sampling is random
    if req.temperature > max_temperature:
        return "temperature"
    if req.n != 1:
        return "n"
    return None


def storable(response: ChatCompletionResponse) -> bool:
    """Only complete, non-empty answers: a truncated or filtered one may be a one-off."""
    if not response.choices:
        return False
    return all(
        choice.finish_reason == "stop" and (choice.message.content or "").strip()
        for choice in response.choices
    )


# ---------- the stored entry ----------
@dataclass(frozen=True)
class CachedEntry:
    key: str
    response: ChatCompletionResponse
    provider: str  # the provider that produced the answer
    model: str
    usage_source: str  # "provider" or "estimated": how the original token counts were obtained
    age_seconds: int


def encode_entry(
    response: ChatCompletionResponse, provider: str, model: str, usage_source: str, stored_at: float
) -> bytes:
    payload = {
        "v": ENTRY_VERSION,
        "stored_at": stored_at,
        "provider": provider,
        "model": model,
        "usage_source": usage_source,
        "response": response.model_dump(mode="json"),
    }
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def decode_entry(raw, key: str, now: float) -> CachedEntry | None:
    """None for anything unreadable or of another version: it is treated as a miss."""
    try:
        data = json.loads(raw)
        if data.get("v") != ENTRY_VERSION:
            return None
        return CachedEntry(
            key=key,
            response=ChatCompletionResponse.model_validate(data["response"]),
            provider=str(data["provider"]),
            model=str(data["model"]),
            usage_source=str(data["usage_source"]),
            age_seconds=max(0, int(now - float(data["stored_at"]))),
        )
    except (ValueError, TypeError, KeyError, AttributeError):
        return None


@dataclass(frozen=True)
class CacheLookup:
    status: str  # HIT | MISS | BYPASS
    key: str | None = None  # set on HIT and MISS: where to store the answer after a MISS
    entry: CachedEntry | None = None


_FAILED = object()


class ExactCache:
    def __init__(
        self,
        redis,
        *,
        ttl: int | None = None,
        max_entry_bytes: int | None = None,
        timeout: float | None = None,
        scope: str | None = None,
        max_temperature: float | None = None,
        cooldown: float = 10.0,
        clock=time.time,
    ):
        self._redis = redis
        self.ttl = settings.cache_ttl_seconds if ttl is None else ttl
        self.max_entry_bytes = (
            settings.cache_max_entry_bytes if max_entry_bytes is None else max_entry_bytes
        )
        self.timeout = settings.cache_timeout_seconds if timeout is None else timeout
        self.scope = settings.cache_scope if scope is None else scope
        self.max_temperature = (
            settings.cache_max_temperature if max_temperature is None else max_temperature
        )
        self.cooldown = cooldown
        self._clock = clock
        self._unavailable_until = 0.0
        self._last_warning = float("-inf")
        self.hits = self.misses = self.bypasses = self.stores = self.skipped = self.errors = 0

    # --- internals ---
    def _available(self) -> bool:
        return self._clock() >= self._unavailable_until

    def _warn(self, message: str, *args) -> None:
        now = self._clock()
        if now - self._last_warning >= WARNING_INTERVAL:
            self._last_warning = now
            logger.warning(message, *args)

    async def _guarded(self, awaitable, operation: str):
        """Run one Redis call with a timeout. On any failure, step aside for `cooldown`."""
        try:
            value = await asyncio.wait_for(awaitable, self.timeout)
        except Exception as exc:  # a timeout, a connection error... never the request's problem
            self.errors += 1
            self._unavailable_until = self._clock() + self.cooldown
            self._warn(
                "cache_unavailable op=%s error=%s; bypassing the cache for %.0fs",
                operation,
                type(exc).__name__,
                self.cooldown,
            )
            return _FAILED
        self._unavailable_until = 0.0
        return value

    # --- public API ---
    async def lookup(self, req: ChatCompletionRequest, key_id: str) -> CacheLookup:
        reason = ineligible_reason(req, self.max_temperature)
        if reason is not None:
            self.bypasses += 1
            logger.debug("cache_bypass reason=%s", reason)
            return CacheLookup("BYPASS")
        scope = f"key:{key_id}" if self.scope == "key" else "global"
        try:
            key = cache_key(req, scope)
        except (ValueError, TypeError):
            self.bypasses += 1
            logger.debug("cache_bypass reason=unhashable")
            return CacheLookup("BYPASS")
        if not self._available():
            self.bypasses += 1
            return CacheLookup("BYPASS")

        raw = await self._guarded(self._redis.get(KEY_PREFIX + key), "get")
        if raw is _FAILED:
            self.bypasses += 1
            return CacheLookup("BYPASS")
        if raw is None:
            self.misses += 1
            return CacheLookup("MISS", key)
        entry = decode_entry(raw, key, self._clock())
        if entry is None:
            self._warn("cache_entry_unreadable key=%s; treating it as a miss", key[:12])
            self.misses += 1
            return CacheLookup("MISS", key)  # the new answer overwrites the unreadable one
        self.hits += 1
        return CacheLookup("HIT", key, entry)

    async def store(
        self,
        key: str,
        response: ChatCompletionResponse,
        provider: str,
        model: str,
        usage_source: str,
    ) -> bool:
        """Store an answer after a MISS. Never raises. False if it was not stored."""
        if not storable(response):
            self.skipped += 1
            return False
        if not self._available():
            return False
        value = encode_entry(response, provider, model, usage_source, self._clock())
        if len(value) > self.max_entry_bytes:
            self.skipped += 1
            logger.debug("cache_skip reason=too_large bytes=%d", len(value))
            return False
        result = await self._guarded(self._redis.set(KEY_PREFIX + key, value, ex=self.ttl), "set")
        if result is _FAILED:
            return False
        self.stores += 1
        return True

    def stats(self) -> dict:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "bypasses": self.bypasses,
            "stores": self.stores,
            "skipped": self.skipped,
            "errors": self.errors,
        }


# ---------- serving a hit ----------
def serve_cache_hit(request, response, ctx, entry: CachedEntry) -> ChatCompletionResponse:
    """Build the response for a cache hit, set its headers, and write its usage record."""
    now = time.time()
    hit = entry.response.model_copy(
        update={"id": f"chatcmpl-{uuid.uuid4().hex}", "created": int(now)}
    )
    usage = TokenUsage(
        hit.usage.prompt_tokens,
        hit.usage.completion_tokens,
        hit.usage.total_tokens,
        entry.usage_source,
    )
    response.headers["X-Gateway-Provider"] = entry.provider
    response.headers["X-Gateway-Model"] = entry.model
    response.headers["X-Gateway-Fallbacks"] = "0"
    response.headers["X-Gateway-Usage-Source"] = entry.usage_source
    response.headers["X-Gateway-Cost-USD"] = format_usd(Decimal(0))  # nothing was spent
    response.headers["Age"] = str(entry.age_seconds)
    submit(
        request.app.state,
        ctx,
        build_record(
            ctx,
            status="ok",
            provider=entry.provider,
            model=entry.model,
            fallbacks=0,
            usage=usage,  # the tokens this answer represents; no provider call was made
            cost=Decimal(0),
            cache_hit=True,
        ),
    )
    logger.info(
        "cache_hit key=%s age=%ds provider=%s model=%s",
        entry.key[:12],
        entry.age_seconds,
        entry.provider,
        entry.model,
    )
    return hit


# ---------- startup and shutdown ----------
async def start_cache(app) -> None:
    app.state.cache = None
    app.state.cache_owned_client = None
    if not settings.cache_enabled:
        logger.info("response cache disabled (CACHE_ENABLED=false)")
        return
    if settings.cache_ttl_seconds < 1:
        logger.error("response cache disabled: CACHE_TTL_SECONDS must be at least 1")
        return
    client = getattr(app.state, REDIS_STATE_ATTR, None)
    if client is None:
        try:
            import redis.asyncio as aioredis

            client = aioredis.from_url(settings.redis_url)  # connects on first use
        except Exception:
            logger.exception("response cache disabled: could not create a Redis client")
            return
        app.state.cache_owned_client = client
    app.state.cache = ExactCache(client)
    logger.info(
        "response cache enabled ttl=%ds scope=%s max_temperature=%s",
        settings.cache_ttl_seconds,
        settings.cache_scope,
        settings.cache_max_temperature,
    )


async def stop_cache(app) -> None:
    cache = getattr(app.state, "cache", None)
    owned = getattr(app.state, "cache_owned_client", None)
    app.state.cache = None
    app.state.cache_owned_client = None
    if cache is not None:
        logger.info("response cache stopped %s", cache.stats())
    if owned is not None:
        try:
            await getattr(owned, "aclose", None)() if hasattr(owned, "aclose") else await owned.close()
        except Exception:
            logger.exception("closing the cache's Redis client failed")