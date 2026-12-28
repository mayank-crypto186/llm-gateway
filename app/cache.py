"""Exact-match response cache (Redis).

Non-streaming chat requests that send a low temperature (or that opt in with
X-Gateway-Cache-Control: opt-in) are answered from Redis when an identical request was
answered before. "Identical" is exact: the same client-visible model, messages, sampling
parameters and cache scope, hashed with SHA-256. (Fuzzy matching is the semantic cache's job.)

Rules that keep it safe:
- only successful, complete answers (finish_reason "stop", non-empty) are stored
- by default entries are private to the key that asked (CACHE_SCOPE=key)
- the prompt is never stored, only its hash; the value holds the model's answer
- Redis problems never fail or slow a request: every call has a short timeout, and after
  a failure the cache steps aside for a while instead of taxing each request
- per-request rules (app/cache_rules.py) can only make the cache stricter or refresh it;
  the one thing they can widen (opt-in) can be switched off by the operator
"""

import asyncio
import hashlib
import json
import logging
import re
import time
import uuid
from dataclasses import dataclass
from decimal import Decimal

from app.cache_rules import CacheRules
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
PURGE_BATCH = 500
PURGE_TIMEOUT = 30.0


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
def ineligible_reason(
    req: ChatCompletionRequest, max_temperature: float, opt_in: bool = False
) -> str | None:
    """Why a request is not cached, or None if it is. Sampling at a higher temperature is
    random, so repeating it should not return the same answer, unless the client opted in.
    Streaming and several choices are never cached, opted in or not."""
    if req.stream:
        return "streaming"
    if not opt_in:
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
    ttl: int | None = None  # how long it was stored for (None for entries written before rules existed)
    semantic_context: str | None = None


def encode_entry(
    response: ChatCompletionResponse,
    provider: str,
    model: str,
    usage_source: str,
    stored_at: float,
    ttl: int | None = None,
    semantic_context: str | None = None,
) -> bytes:
    payload = {
        "v": ENTRY_VERSION,
        "stored_at": stored_at,
        "ttl": ttl,
        "provider": provider,
        "model": model,
        "usage_source": usage_source,
        "response": response.model_dump(mode="json"),
    }
    if semantic_context is not None:
        payload["semantic_context"] = semantic_context
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def decode_entry(raw, key: str, now: float) -> CachedEntry | None:
    """None for anything unreadable or of another version: it is treated as a miss."""
    try:
        data = json.loads(raw)
        if data.get("v") != ENTRY_VERSION:
            return None
        ttl = data.get("ttl")
        if isinstance(ttl, bool) or not isinstance(ttl, int) or ttl < 1:
            ttl = None
        return CachedEntry(
            key=key,
            response=ChatCompletionResponse.model_validate(data["response"]),
            provider=str(data["provider"]),
            model=str(data["model"]),
            usage_source=str(data["usage_source"]),
            age_seconds=max(0, int(now - float(data["stored_at"]))),
            ttl=ttl,
            semantic_context=data.get("semantic_context"),
        )
    except (ValueError, TypeError, KeyError, AttributeError):
        return None


@dataclass(frozen=True)
class CacheLookup:
    status: str  # HIT | MISS | REFRESH | BYPASS
    key: str | None = None  # set on HIT, MISS and REFRESH: where to store the answer afterwards
    entry: CachedEntry | None = None
    reason: str | None = None  # why a request was bypassed


_FAILED = object()


class ExactCache:
    def __init__(
        self,
        redis,
        *,
        ttl: int | None = None,
        max_ttl: int | None = None,
        max_entry_bytes: int | None = None,
        timeout: float | None = None,
        scope: str | None = None,
        max_temperature: float | None = None,
        allow_opt_in: bool | None = None,
        cooldown: float = 10.0,
        clock=time.time,
    ):
        self._redis = redis
        self.max_ttl = max(1, settings.cache_max_ttl_seconds if max_ttl is None else max_ttl)
        wanted_ttl = settings.cache_ttl_seconds if ttl is None else ttl
        if wanted_ttl > self.max_ttl:
            logger.warning(
                "CACHE_TTL_SECONDS (%d) is above CACHE_MAX_TTL_SECONDS (%d); using the maximum",
                wanted_ttl,
                self.max_ttl,
            )
        self.ttl = max(1, min(wanted_ttl, self.max_ttl))
        self.max_entry_bytes = (
            settings.cache_max_entry_bytes if max_entry_bytes is None else max_entry_bytes
        )
        self.timeout = settings.cache_timeout_seconds if timeout is None else timeout
        self.scope = settings.cache_scope if scope is None else scope
        self.max_temperature = (
            settings.cache_max_temperature if max_temperature is None else max_temperature
        )
        self.allow_opt_in = settings.cache_allow_opt_in if allow_opt_in is None else allow_opt_in
        self.cooldown = cooldown
        self._clock = clock
        self._unavailable_until = 0.0
        self._last_warning = float("-inf")
        self.hits = self.misses = self.bypasses = self.stores = self.skipped = self.errors = 0
        self.refreshes = self.stale = self.purged = 0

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

    def _bypass(self, reason: str) -> CacheLookup:
        self.bypasses += 1
        logger.debug("cache_bypass reason=%s", reason)
        return CacheLookup("BYPASS", reason=reason)

    # --- public API ---
    def effective_ttl(self, rules: CacheRules | None = None) -> int:
        """How long an answer stored for this request is kept: the request's ttl if it
        sent one, otherwise the default, never more than the maximum."""
        wanted = rules.ttl if rules is not None and rules.ttl is not None else self.ttl
        return max(1, min(wanted, self.max_ttl))

    async def lookup(
        self, req: ChatCompletionRequest, key_id: str, rules: CacheRules | None = None
    ) -> CacheLookup:
        rules = rules or CacheRules()
        if rules.no_store:
            return self._bypass("no_store")
        reason = ineligible_reason(req, self.max_temperature, rules.opt_in and self.allow_opt_in)
        if reason in ("no_temperature", "temperature") and rules.opt_in and not self.allow_opt_in:
            reason = "opt_in_disabled"
        if reason is not None:
            return self._bypass(reason)
        scope = f"key:{key_id}" if self.scope == "key" else "global"
        try:
            key = cache_key(req, scope)
        except (ValueError, TypeError):
            return self._bypass("unhashable")
        if not self._available():
            return self._bypass("unavailable")
        if rules.no_cache:
            self.refreshes += 1
            return CacheLookup("REFRESH", key)  # no read: the new answer replaces the entry

        raw = await self._guarded(self._redis.get(KEY_PREFIX + key), "get")
        if raw is _FAILED:
            return self._bypass("unavailable")
        if raw is None:
            self.misses += 1
            return CacheLookup("MISS", key)
        entry = decode_entry(raw, key, self._clock())
        if entry is None:
            self._warn("cache_entry_unreadable key=%s; treating it as a miss", key[:12])
            self.misses += 1
            return CacheLookup("MISS", key)  # the new answer overwrites the unreadable one
        if rules.max_age is not None and entry.age_seconds >= rules.max_age:
            self.stale += 1
            self.misses += 1
            return CacheLookup("MISS", key)  # too old for this client: the fresh answer replaces it
        self.hits += 1
        return CacheLookup("HIT", key, entry)

    async def fetch(
        self, key: str, context: str, rules: CacheRules
    ) -> CachedEntry | None:
        """Resolve a semantic pointer only to an entry bound to the same context."""
        if (self.scope != "key" or rules.no_store or rules.no_cache or rules.no_semantic
                or not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{64}", key)
                or not self._available()):
            return None
        raw = await self._guarded(self._redis.get(KEY_PREFIX + key), "get")
        if raw is _FAILED or raw is None:
            return None
        entry = decode_entry(raw, key, self._clock())
        if (entry is None or entry.semantic_context != context or not storable(entry.response)
                or (entry.ttl is not None and entry.age_seconds >= entry.ttl)
                or (rules.max_age is not None and entry.age_seconds >= rules.max_age)):
            return None
        return entry

    async def store(
        self,
        key: str,
        response: ChatCompletionResponse,
        provider: str,
        model: str,
        usage_source: str,
        ttl: int | None = None,
        *,
        semantic_context: str | None = None,
    ) -> bool:
        """Store an answer after a MISS or REFRESH. Never raises. False if it was not stored."""
        if not storable(response):
            self.skipped += 1
            return False
        if not self._available():
            return False
        keep_for = max(1, min(int(ttl), self.max_ttl)) if ttl is not None else self.ttl
        value = encode_entry(response, provider, model, usage_source, self._clock(), keep_for, semantic_context)
        if len(value) > self.max_entry_bytes:
            self.skipped += 1
            logger.debug("cache_skip reason=too_large bytes=%d", len(value))
            return False
        result = await self._guarded(
            self._redis.set(KEY_PREFIX + key, value, ex=keep_for), "set"
        )
        if result is _FAILED:
            return False
        self.stores += 1
        return True

    async def purge(self) -> int:
        """Delete every cached answer (only cache:exact:* keys: the rate limiter's and the
        breaker's keys live in the same Redis and are never touched). An admin operation,
        so Redis errors are raised to the caller. Uses SCAN and batched UNLINK, never KEYS."""
        deleted = await asyncio.wait_for(self._purge(), PURGE_TIMEOUT)
        self.purged += deleted
        return deleted

    async def _purge(self) -> int:
        deleted = 0
        batch: list = []
        async for name in self._redis.scan_iter(match=KEY_PREFIX + "*", count=PURGE_BATCH):
            batch.append(name)
            if len(batch) >= PURGE_BATCH:
                deleted += await self._remove(batch)
                batch = []
        if batch:
            deleted += await self._remove(batch)
        return deleted

    async def _remove(self, names: list) -> int:
        remove = getattr(self._redis, "unlink", None) or self._redis.delete
        return int(await remove(*names))

    def stats(self) -> dict:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "bypasses": self.bypasses,
            "refreshes": self.refreshes,
            "stale": self.stale,
            "stores": self.stores,
            "skipped": self.skipped,
            "errors": self.errors,
            "purged": self.purged,
        }


# ---------- helpers used by the endpoint ----------
def apply_cache_headers(response, lookup: CacheLookup) -> None:
    response.headers["X-Gateway-Cache"] = lookup.status
    if lookup.status == "BYPASS" and lookup.reason:
        response.headers["X-Gateway-Cache-Reason"] = lookup.reason


async def store_after_miss(
    cache,
    lookup: CacheLookup | None,
    rules: CacheRules | None,
    response,
    result: ChatCompletionResponse,
    provider: str,
    model: str,
    usage_source: str,
    *,
    semantic_context: str | None = None,
) -> bool:
    """After a MISS or REFRESH: store the answer, and tell the client how long it is kept."""
    if cache is None or lookup is None or lookup.key is None:
        return False
    ttl = cache.effective_ttl(rules)
    stored = await cache.store(lookup.key, result, provider, model, usage_source, ttl=ttl,
                               semantic_context=semantic_context)
    if stored:
        response.headers["X-Gateway-Cache-Ttl"] = str(ttl)
    return stored


def serve_cache_hit(request, response, ctx, entry: CachedEntry, *,
                    match: str = "exact", similarity: float | None = None) -> ChatCompletionResponse:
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
    response.headers["X-Gateway-Cache"] = "HIT"
    response.headers["X-Gateway-Cache-Match"] = match
    if similarity is not None:
        response.headers["X-Gateway-Cache-Similarity"] = f"{similarity:.6f}"
    response.headers["Age"] = str(entry.age_seconds)
    if entry.ttl is not None:
        response.headers["X-Gateway-Cache-Ttl"] = str(max(0, entry.ttl - entry.age_seconds))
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
    cache = ExactCache(client)
    app.state.cache = cache
    logger.info(
        "response cache enabled ttl=%ds max_ttl=%ds scope=%s max_temperature=%s opt_in=%s",
        cache.ttl,
        cache.max_ttl,
        cache.scope,
        cache.max_temperature,
        cache.allow_opt_in,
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
            close = getattr(owned, "aclose", None) or owned.close
            await close()
        except Exception:
            logger.exception("closing the cache's Redis client failed")