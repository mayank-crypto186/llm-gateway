"""Admin API: create, list, inspect and revoke gateway API keys.

Authenticated with a separate ADMIN_TOKEN (never a gateway key). With no token, or one
shorter than 32 characters, the whole API is disabled and every route returns 404.
The key hash is never returned, and the raw key is returned once, at creation.
"""

import logging
import secrets
from datetime import datetime, timezone
from decimal import Decimal
from typing import Annotated

from fastapi import APIRouter, Depends, Header, Path, Query, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from app.admin_store import (
    KeyRecord,
    KeyStore,
    KeyUsage,
    PostgresKeyStore,
    UnsupportedFieldError,
)
from app.config import settings
from app.loadtest_safety import PROTOCOL, verify_fake_provider
from app.security import display_prefix, generate_api_key, hash_api_key  # display_prefix: your function's name

logger = logging.getLogger("gateway.admin")

MIN_ADMIN_TOKEN_LENGTH = 32


# ---------- errors (same body shape as the rest of the gateway) ----------
class AdminError(Exception):
    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        error_type: str = "invalid_request_error",
        headers: dict | None = None,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.error_type = error_type
        self.headers = headers or {}


async def admin_error_handler(request: Request, exc: AdminError):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"message": exc.message, "type": exc.error_type, "code": exc.code}},
        headers=exc.headers,
    )


def _key_not_found() -> AdminError:
    return AdminError(404, "key_not_found", "No key with that id")


# ---------- authentication ----------
def admin_enabled() -> bool:
    return len(settings.admin_token) >= MIN_ADMIN_TOKEN_LENGTH


def require_admin(request: Request, authorization: str | None = Header(default=None)) -> None:
    if not admin_enabled():
        raise AdminError(404, "admin_disabled", "The admin API is not enabled")
    scheme, _, supplied = (authorization or "").partition(" ")
    supplied = supplied.strip()
    valid = (
        scheme.lower() == "bearer"
        and bool(supplied)
        and secrets.compare_digest(supplied.encode("utf-8"), settings.admin_token.encode("utf-8"))
    )
    if not valid:
        logger.warning("admin_auth_failed method=%s path=%s", request.method, request.url.path)
        raise AdminError(
            401,
            "invalid_admin_token",
            "Missing or invalid admin token. Send 'Authorization: Bearer <admin token>'.",
            "authentication_error",
            {"WWW-Authenticate": "Bearer"},
        )


def get_store(request: Request) -> KeyStore:
    store = getattr(request.app.state, "key_store", None)
    if store is None:
        raise AdminError(
            503, "admin_unavailable", "The admin API needs the database, which is not available",
            "api_error",
        )
    return store


# ---------- request and response models ----------
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


class CreateKeyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Name

    rate_limit: int | None = Field(
        default=None,
        ge=1,
        le=1_000_000,
    )

    daily_budget: Decimal | None = Field(
        default=None,
        ge=0,
        max_digits=10,
        decimal_places=4,
    )

    monthly_budget: Decimal | None = Field(
        default=None,
        ge=0,
        max_digits=12,
        decimal_places=4,
    )

    @field_validator("name")
    @classmethod
    def no_control_characters(cls, value: str) -> str:
        if not value.isprintable():
            raise ValueError("name must not contain control characters")

        return value

class KeyOut(BaseModel):
    id: str
    name: str
    prefix: str | None
    created_at: datetime | None
    revoked: bool
    rate_limit: int | None
    daily_budget: str | None  # USD, as a string (never a float)
    monthly_budget: str | None


class CreatedKeyOut(KeyOut):
    key: str  # the raw key: shown only here, once


class WindowOut(BaseModel):
    requests: int
    tokens: int
    cost_usd: str


class UsageOut(BaseModel):
    day: WindowOut
    month: WindowOut
    total: WindowOut
    unpriced_requests: int
    last_used_at: datetime | None
    day_starts_at: datetime
    month_starts_at: datetime


class KeyDetailOut(KeyOut):
    usage: UsageOut | None  # None when usage logging has no table yet


class KeyListOut(BaseModel):
    object: str = "list"
    data: list[KeyOut]
    limit: int
    offset: int
    has_more: bool


def _money(value: Decimal | None) -> str | None:
    return None if value is None else format(value, "f")


def key_out(record: KeyRecord) -> dict:
    return {
        "id": record.id,
        "name": record.name,
        "prefix": record.prefix,
        "created_at": record.created_at,
        "revoked": record.revoked,
        "rate_limit": record.rate_limit,
        "daily_budget": _money(record.daily_budget),
        "monthly_budget": _money(record.monthly_budget),
    }


def usage_out(usage: KeyUsage, day_start: datetime, month_start: datetime) -> dict:
    return {
        "day": {
            "requests": usage.day_requests,
            "tokens": usage.day_tokens,
            "cost_usd": _money(usage.day_cost),
        },
        "month": {
            "requests": usage.month_requests,
            "tokens": usage.month_tokens,
            "cost_usd": _money(usage.month_cost),
        },
        "total": {
            "requests": usage.total_requests,
            "tokens": usage.total_tokens,
            "cost_usd": _money(usage.total_cost),
        },
        "unpriced_requests": usage.unpriced_requests,
        "last_used_at": usage.last_used_at,
        "day_starts_at": day_start,
        "month_starts_at": month_start,
    }


# ---------- routes ----------
router = APIRouter(prefix="/admin", include_in_schema=False, dependencies=[Depends(require_admin)])

KeyId = Annotated[str, Path(min_length=1, max_length=64)]


@router.get("/loadtest/preflight")
async def loadtest_preflight(request: Request, response: Response, model: str = Query(min_length=1)):
    if not await verify_fake_provider(request.app.state, model):
        raise AdminError(503, "loadtest_not_safe", "Fake-only load-test preflight failed", "api_error")
    response.headers["Cache-Control"] = "no-store"
    return {"fake_only": True, "protocol": PROTOCOL, "model": model}



@router.post("/keys", status_code=201, response_model=CreatedKeyOut)
async def create_key(
    body: CreateKeyRequest, response: Response, store: KeyStore = Depends(get_store)
):
    raw_key = generate_api_key()
    try:
        record = await store.create(
            name=body.name,
            key_hash=hash_api_key(raw_key),
            prefix=display_prefix(raw_key),
            rate_limit=body.rate_limit,
            daily_budget=body.daily_budget,
            monthly_budget=body.monthly_budget,
        )
    except UnsupportedFieldError as exc:
        raise AdminError(
            400,
            "unsupported_field",
            f"This gateway's key table has no '{exc.args[0]}' setting",
        ) from exc
    response.headers["Cache-Control"] = "no-store"
    logger.info(
        "admin_key_created id=%s name=%r rate_limit=%s daily_budget=%s monthly_budget=%s",
        record.id,
        record.name,
        record.rate_limit,
        _money(record.daily_budget),
        _money(record.monthly_budget),
    )
    return {**key_out(record), "key": raw_key}


@router.get("/keys", response_model=KeyListOut)
async def list_keys(
    include_revoked: bool = True,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    store: KeyStore = Depends(get_store),
):
    records = await store.list(include_revoked=include_revoked, limit=limit + 1, offset=offset)
    return {
        "object": "list",
        "data": [key_out(record) for record in records[:limit]],
        "limit": limit,
        "offset": offset,
        "has_more": len(records) > limit,
    }


@router.get("/keys/{key_id}", response_model=KeyDetailOut)
async def get_key(key_id: KeyId, store: KeyStore = Depends(get_store)):
    record = await store.get(key_id)
    if record is None:
        raise _key_not_found()
    now = datetime.now(timezone.utc)
    day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    month_start = day_start.replace(day=1)
    usage = await store.usage_summary(record.id, day_start, month_start)
    return {
        **key_out(record),
        "usage": usage_out(usage, day_start, month_start) if usage is not None else None,
    }


@router.post("/keys/{key_id}/revoke", response_model=KeyOut)
async def revoke_key(key_id: KeyId, store: KeyStore = Depends(get_store)):
    record = await store.revoke(key_id)
    if record is None:
        raise _key_not_found()
    logger.info("admin_key_revoked id=%s name=%r", record.id, record.name)
    return key_out(record)

@router.post("/cache/purge")
async def purge_cache(request: Request):
    """Delete every cached answer. Only cache:exact:* keys are touched: the rate limiter's
    and the breaker's keys live in the same Redis and are left alone."""
    cache = getattr(request.app.state, "cache", None)
    if cache is None:
        raise AdminError(409, "cache_disabled", "The response cache is not enabled")
    try:
        deleted = await cache.purge()
    except Exception:
        logger.exception("admin_cache_purge_failed")
        raise AdminError(503, "cache_unavailable", "Could not reach the cache", "api_error")
    result = {"deleted": deleted}
    semantic = getattr(request.app.state, "semantic", None)
    if semantic is not None:
        try:
            result["semantic_deleted"] = await semantic.purge()
        except Exception:
            logger.exception("admin_semantic_purge_failed")
            raise AdminError(503, "semantic_index_unavailable",
                             "Exact cache purged; semantic pointer purge failed", "api_error")
    logger.info("admin_cache_purged deleted=%d semantic_deleted=%s",
                deleted, result.get("semantic_deleted"))
    return result

# ---------- wiring ----------
def register_admin(app) -> None:
    """Mount the routes and the error handler (called once, when the app is built)."""
    app.include_router(router)
    app.add_exception_handler(AdminError, admin_error_handler)


def setup_admin(app) -> None:
    """Called at startup: create the key store and say whether the API is enabled."""
    pool = getattr(app.state, "db_pool", None)
    app.state.key_store = PostgresKeyStore(pool) if pool is not None else None
    token = settings.admin_token
    if not token:
        logger.info("admin API disabled (ADMIN_TOKEN is not set)")
    elif len(token) < MIN_ADMIN_TOKEN_LENGTH:
        logger.error(
            "admin API disabled: ADMIN_TOKEN must be at least %d characters",
            MIN_ADMIN_TOKEN_LENGTH,
        )
    elif pool is None:
        logger.warning("admin API enabled but there is no database pool; routes will return 503")
    else:
        logger.info("admin API enabled")