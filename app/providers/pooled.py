"""Shared credential handling for HTTP providers. Retries belong to resilience.py."""
from contextlib import asynccontextmanager
import math

import httpx

from app.config import settings
from app.provider_keys import (
    KeyLease, KeyPool, NoKeyAvailable, ProviderKey, RpmUnavailable, load_provider_keys,
)
from app.providers.base import Provider, ProviderError, error_from_status, parse_retry_after
from app.ratelimit import TokenBucketLimiter


class PooledProvider(Provider):
    def __init__(self, api_key: str | None, key_pool: KeyPool | None):
        if key_pool is not None:
            if key_pool.provider != self.name or api_key is not None:
                raise ValueError("Expected only a matching provider pool")
            self.key_pool = key_pool
            return
        plural = getattr(settings, f"{self.name}_api_keys")
        rpm = getattr(settings, f"{self.name}_key_rpm")
        if not api_key and plural is not None:
            keys = load_provider_keys(self.name, plural, rpm)
        else:
            single = api_key or getattr(settings, f"{self.name}_api_key")
            keys = [ProviderKey(f"{self.name}-1", single, rpm)] if single else []
        self.key_pool = KeyPool(self.name, keys, strategy=settings.provider_key_strategy) if keys else None

    @property
    def api_key(self) -> str:
        """Fake-only safety checks require exactly one dummy credential."""
        if self.key_pool and len(self.key_pool.keys) == 1:
            return self.key_pool.keys[0].secret
        return ""

    def bind_redis(self, redis):
        if self.key_pool is not None:
            limiter = None
            if redis is not None and any(key.rpm for key in self.key_pool.keys):
                limiter = TokenBucketLimiter(redis)
                if not callable(limiter.check_provider) or not callable(limiter._script):
                    raise RpmUnavailable("Provider RPM requires a usable Redis script")
            self.key_pool.bind_redis(redis, limiter)

    @asynccontextmanager
    async def _lease(self):
        if self.key_pool is None:
            raise ProviderError(500, "missing_api_key", "Provider API key is not set", provider=self.name)
        try:
            lease = await self.key_pool.acquire()
        except RpmUnavailable:
            raise ProviderError(503, "provider_rpm_unavailable", "Provider quota check unavailable",
                                provider=self.name, retry_after=5) from None
        except NoKeyAvailable as exc:
            raise ProviderError(503, "provider_keys_unavailable", "No provider key available",
                                provider=self.name, retry_after=exc.retry_after_s, failure_scope="pool",
                                pool_wait=self.key_pool.availability.wait_s) from None
        async with lease:
            yield lease

    def _to_error(self, resp: httpx.Response) -> ProviderError:
        return error_from_status(self.name, resp.status_code, "Provider request failed", parse_retry_after(resp))

    def _throttle_scope(self, resp: httpx.Response) -> str:
        # Override only for a documented provider signal. Neither adapter
        # currently trusts X-RateLimit-Scope or infers scope from pool size.
        return "unconfirmed"

    async def _check_response(self, lease: KeyLease, resp: httpx.Response):
        if resp.status_code == 200:
            return
        if resp.status_code == 429:
            seconds = parse_retry_after(resp)
            if seconds is None or not math.isfinite(seconds):
                # Let the existing retry loop wait out a headerless single-key 429.
                seconds = 0.25 if len(self.key_pool.keys) == 1 else None
            scope = self._throttle_scope(resp)
            if scope == "provider":
                raise error_from_status(self.name, 429, "Provider rate limit exceeded", seconds)
            cooldown = await lease.mark_rate_limited(seconds)
            err = error_from_status(self.name, 429, "Provider rate limit exceeded")
            err.failure_scope = "credential" if scope == "credential" else "unconfirmed"
            err.pool_wait = self.key_pool.availability.wait_s
            if self.key_pool.cooldown_wait_s() > 0:
                err.retry_after = cooldown
            raise err
        if resp.status_code == 401:
            await lease.mark_invalid()
            raise ProviderError(502, "provider_auth_error", "Provider credential rejected",
                                False, self.name, 401, failure_scope="credential")
        raise self._to_error(resp)

    async def _post(self, url, payload):
        async with self._lease() as lease, self.client.stream(
            "POST", url, json=payload, headers=self._headers(lease.key.secret)
        ) as resp:
            await self._check_response(lease, resp)
            await resp.aread()
            return resp

    async def health(self) -> bool:
        try:
            async with self._lease() as lease, self.client.stream(
                "GET", f"{self.base_url}/models", headers=self._headers(lease.key.secret),
                params={"pageSize": 1} if self.name == "gemini" else None, timeout=5.0,
            ) as resp:
                await self._check_response(lease, resp)
                await resp.aread()
                return True
        except (httpx.RequestError, ProviderError):
            return False

    async def aclose(self) -> None:
        self.bind_redis(None)
        await self.client.aclose()
