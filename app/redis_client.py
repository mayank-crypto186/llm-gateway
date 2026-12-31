"""Redis connection and key naming.

Short timeouts on purpose: if Redis is slow, a request should not hang waiting for it.
Everything that uses Redis must decide what to do when it is unavailable (fail open or fail closed).
"""
import os
from uuid import UUID

import redis.asyncio as aioredis


def create_redis(url: str | None = None) -> aioredis.Redis:
    return aioredis.from_url(
        url or os.environ["REDIS_URL"],
        decode_responses=True,
        socket_connect_timeout=0.5,
        socket_timeout=0.5,
        health_check_interval=30,
    )


# Key naming: one prefix per feature, agreed between Person A and Person B.
def breaker_key(provider: str) -> str:
    return f"cb:{provider}"


def ratelimit_key(api_key_id: str | UUID) -> str:
    """Normalize database UUIDs so equivalent IDs share one bucket."""
    return f"rl:{_key_uuid(api_key_id)}"


def spend_key(api_key_id: str | UUID, period: str, stamp: str) -> str:
    """UTC daily (YYYYMMDD) and monthly (YYYYMM) spend buckets."""
    if period not in ("d", "m") or len(stamp) != (8 if period == "d" else 6) or not stamp.isdigit():
        raise ValueError("Invalid spend period")
    return f"gw:spend:{_key_uuid(api_key_id)}:{period}:{stamp}"


def _key_uuid(api_key_id: str | UUID) -> UUID:
    if isinstance(api_key_id, UUID):
        return api_key_id
    if not isinstance(api_key_id, str) or len(api_key_id) != 36:
        raise ValueError("Expected an API key UUID")
    try:
        identifier = UUID(api_key_id)
    except ValueError:
        raise ValueError("Expected an API key UUID") from None
    if str(identifier) != api_key_id.lower():
        raise ValueError("Expected an API key UUID")
    return identifier


def keycooldown_key(provider: str, key_id: str) -> str:
    return f"gw:keycool:{provider}:{key_id}"


def provider_ratelimit_key(provider: str, key_id: str) -> str:
    return f"gw:provider_rl:{provider}:{key_id}"
