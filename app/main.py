import logging
import math
import time
from contextlib import AsyncExitStack, asynccontextmanager

import httpx
from fastapi import Depends, FastAPI, Request, Response
from fastapi.responses import JSONResponse
from redis.asyncio import Redis

from app.auth import ApiKey, require_api_key
from app.breaker import InMemoryBreakerStore
from app.breaker_store import FailOpenBreakerStore, RedisBreakerStore
from app.budget import BudgetTracker, FailOpenBudgetTracker
from app.budget_deps import record_spend, require_budgeted_key
from app.config import settings
from app.db import lifespan as db_lifespan
from app.errors import register_error_handlers
from app.logging_setup import setup_logging
from app.middleware import RequestIDMiddleware
from app.pricing import calculate_cost, format_usd, load_prices, log_unpriced
from app.provider_health import HealthTracker
from app.provider_keys import verify_rpm_redis
from app.providers.base import ProviderError, make_timeout
from app.loadtest_safety import require_fake_loadtest, validate_fake_settings
from app.providers.gemini import GeminiProvider
from app.providers.groq import GroqProvider
from app.providers.pooled import PooledProvider
from app.ratelimit import FailOpenRateLimiter, TokenBucketLimiter
from app.ratelimit_middleware import RateLimitHeadersMiddleware
from app.resilience import call_with_fallback
from app.router import load_router
from app.routing import apply_route_headers, load_routing, route_request
from app.routes_models import router as models_router
from app.routes_status import router as status_router
from app.schemas import ChatCompletionRequest, ChatCompletionResponse
from app.streaming import stream_response
from app.admin import register_admin, setup_admin
from app.tokens import apply_usage, start_encoder_loading
from app.cache import apply_cache_headers, serve_cache_hit, start_cache, stop_cache, store_after_miss
from app.cache_rules import CacheControlError, parse_cache_control
from app.semantic import apply_semantic_headers, start_semantic, stop_semantic
from app.usage_log import (
    UsageContext,
    build_record,
    current_request_id,
    log_error_usage,
    make_stream_usage_hook,
    start_usage_logging,
    stop_usage_logging,
    submit,
)


# Keep the authentication dependency available for existing ASGI overrides.
__all__ = ["app", "require_api_key"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    def clear_runtime_state():
        app.state.budget_tracker = None
        app.state.rate_limiter = None
        app.state.breaker_store = None
        app.state.usage_logger = None
        app.state.cache = None
        app.state.semantic = None
        app.state.routing = None
        app.state.loadtest_fake_only = False

        # An absent Redis attribute denotes an unconfigured client.
        if hasattr(app.state, "redis"):
            del app.state.redis

    # Prevent stale runtime references across application lifecycles.
    clear_runtime_state()
    validate_fake_settings(settings)
    rpm_enabled = settings.groq_key_rpm is not None or settings.gemini_key_rpm is not None
    if rpm_enabled and not settings.redis_url.strip():
        raise ValueError("Provider RPM requires a configured REDIS_URL")

    if not settings.budget_fail_open and not settings.redis_url.strip():
        raise ValueError("BUDGET_FAIL_OPEN=false requires a configured REDIS_URL")

    async with AsyncExitStack() as cleanup:
        # Initialize and register database lifecycle cleanup.
        await cleanup.enter_async_context(db_lifespan(app))

        # Initialize shared Redis client, circuit breaker and rate limiter.
        if settings.redis_url:
            redis = Redis.from_url(
                settings.redis_url,
                decode_responses=True,
                socket_connect_timeout=0.5,
                socket_timeout=0.5,
                health_check_interval=30,
            )

            cleanup.push_async_callback(redis.aclose)
            cleanup.callback(clear_runtime_state)

            for name in ("groq", "gemini"):
                if getattr(settings, f"{name}_key_rpm") is not None:
                    await verify_rpm_redis(redis, name)
            app.state.redis = redis
            app.state.budget_tracker = FailOpenBudgetTracker(
                BudgetTracker(redis), fail_open=settings.budget_fail_open
            )

            if callable(getattr(redis, "register_script", None)):
                app.state.breaker_store = FailOpenBreakerStore(
                    RedisBreakerStore(redis)
                )

                app.state.rate_limiter = FailOpenRateLimiter(
                    TokenBucketLimiter(redis)
                )

            else:
                logging.getLogger("gateway.ratelimit").warning(
                    "Redis client lacks register_script support. "
                    "Rate limiting is disabled."
                )

        elif settings.breaker_enabled:
            # Keep one process-local breaker store shared by both request paths.
            cleanup.callback(clear_runtime_state)
            app.state.breaker_store = InMemoryBreakerStore()

        # Register provider cleanup immediately after initialization.
        def make_provider(cls):
            if settings.loadtest_fake_only:
                # Disable environment proxies and redirects for the fake-only path.
                client = httpx.AsyncClient(
                    timeout=make_timeout(), trust_env=False, follow_redirects=False
                )
                cleanup.push_async_callback(client.aclose)
                provider = cls(client=client)
            else:
                provider = cls()
                cleanup.push_async_callback(provider.aclose)
            if isinstance(provider, PooledProvider):
                provider.bind_redis(getattr(app.state, "redis", None) if app.state.rate_limiter else None)
                if settings.loadtest_fake_only:
                    cleanup.callback(provider.bind_redis, None)
            return provider

        groq = make_provider(GroqProvider)
        gemini = make_provider(GeminiProvider)

        app.state.providers = {
            "groq": groq,
            "gemini": gemini,
        }

        app.state.loadtest_fake_only = settings.loadtest_fake_only
        cleanup.callback(setattr, app.state, "loadtest_fake_only", False)

        # Load model routing configuration.
        app.state.router = load_router(
            set(app.state.providers)
        )
        app.state.routing = load_routing(app.state.router)
        cleanup.callback(setattr, app.state, "routing", None)

        # Load and validate model pricing configuration.
        app.state.prices = load_prices(
            set(app.state.providers)
        )

        # Warn about routed models without complete pricing.
        log_unpriced(
            app.state.prices,
            app.state.router,
        )

        # Shut down the cache after usage logging and before shared Redis.
        cleanup.push_async_callback(stop_cache, app)
        cleanup.push_async_callback(stop_semantic, app)

        # Register usage logger cleanup before initialization.
        # AsyncExitStack executes callbacks in reverse registration order,
        # so usage records are flushed before the database pool closes.
        cleanup.push_async_callback(
            stop_usage_logging,
            app,
        )

        await start_usage_logging(app)
        setup_admin(app)
        await start_cache(app)
        await start_semantic(app)

        # Initialize token estimation in the background.
        start_encoder_loading()

        yield


app = FastAPI(
    title="LLM Gateway",
    version="0.3.0",
    lifespan=lifespan,
)


app.state.health = HealthTracker()

setup_logging()

app.add_middleware(RateLimitHeadersMiddleware)
app.add_middleware(RequestIDMiddleware)

register_error_handlers(app)

app.include_router(models_router)
app.include_router(status_router)
register_admin(app)


@app.exception_handler(ProviderError)
async def provider_error_handler(request: Request, exc: ProviderError):
    # Record failed chat requests without changing their error response.
    log_error_usage(request, exc)

    headers = {}

    if exc.retry_after is not None and exc.code in (
        "provider_circuit_open", "provider_keys_unavailable", "provider_rpm_unavailable",
    ):
        headers["Retry-After"] = str(
            max(1, math.ceil(exc.retry_after))
        )

    return JSONResponse(
        status_code=exc.status_code,
        content=exc.to_dict(),
        headers=headers,
    )


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post(
    "/v1/chat/completions",
    response_model=ChatCompletionResponse,
)
async def chat_completions(
    req: ChatCompletionRequest,
    request: Request,
    response: Response,
    api_key: ApiKey = Depends(require_budgeted_key),
):
    require_fake_loadtest(request)
    # Stream cost calculation must also work when the usage writer is disabled.
    ctx = None
    budget = getattr(request.app.state, "budget_tracker", None)

    # Cache hits need a usage context even when the usage writer is disabled.
    if (
        getattr(request.app.state, "usage_logger", None) is not None
        or (req.stream and budget is not None)
        or (not req.stream and getattr(request.app.state, "cache", None) is not None)
    ):
        ctx = UsageContext(
            key_id=str(api_key.id),
            requested_model=req.model,
            started=time.monotonic(),
            request_id=current_request_id(),
            streamed=req.stream,
        )

        request.state.usage_ctx = ctx

    providers = request.app.state.providers
    routed = route_request(
        request.app.state,
        req,
        override=request.headers.get("x-gateway-route") if settings.routing_allow_override else None,
        enabled=settings.routing_enabled,
    )
    targets = routed.targets
    if ctx is not None:
        ctx.route_tier, ctx.route_rule = routed.tier, routed.rule
    apply_route_headers(response, routed)
    # Only cache identity changes; provider requests retain the original request
    # and the resolved serving model, and usage retains the client's model name.
    cache_req = (
        req.model_copy(update={"model": routed.cache_model})
        if routed.tier is not None else req
    )

    if req.stream:
        streaming = await stream_response(
            providers,
            targets,
            req,
            request.app.state.health,
            breaker_store=getattr(
                request.app.state,
                "breaker_store",
                None,
            ),
            settle_cost=lambda cost: record_spend(request, api_key, cost),
            usage_hook=(
                make_stream_usage_hook(
                    request,
                    ctx,
                    req.messages,
                )
                if ctx is not None
                else None
            ),
        )
        apply_route_headers(streaming, routed)
        return streaming

    async def tracked_chat(target):
        async with request.app.state.health.track(target.provider):
            return await providers[target.provider].chat(
                req.model_copy(
                    update={"model": target.model}
                )
            )

    cache = getattr(request.app.state, "cache", None)
    semantic = getattr(request.app.state, "semantic", None)
    sem = None
    rules = None
    lookup = None
    if cache is not None:
        try:
            rules = parse_cache_control(request.headers.get("x-gateway-cache-control"))
        except CacheControlError as exc:
            raise ProviderError(400, "invalid_cache_control", str(exc), False) from exc
        lookup = await cache.lookup(cache_req, ctx.key_id, rules)
        apply_cache_headers(response, lookup)
        if lookup.entry is not None:
            return serve_cache_hit(request, response, ctx, lookup.entry)
        if semantic is not None:
            sem = await semantic.lookup(cache, cache_req, ctx.key_id, rules, lookup)
            apply_semantic_headers(response, sem)
            if sem.entry is not None:
                return serve_cache_hit(
                    request, response, ctx, sem.entry, match="semantic",
                    similarity=sem.similarity,
                )

    result, target, fallbacks = await call_with_fallback(
        targets,
        tracked_chat,
        breaker_store=getattr(
            request.app.state,
            "breaker_store",
            None,
        ),
    )

    response.headers["X-Gateway-Provider"] = target.provider
    response.headers["X-Gateway-Model"] = target.model
    response.headers["X-Gateway-Fallbacks"] = str(fallbacks)

    # Settle provider-reported or estimated token usage.
    usage = apply_usage(
        req.messages,
        result,
        target.provider,
        target.model,
    )

    response.headers["X-Gateway-Usage-Source"] = usage.source

    # Calculate cost using the actual serving provider and model.
    cost_amount = None

    prices = getattr(
        request.app.state,
        "prices",
        None,
    )

    if prices is not None:
        cost = calculate_cost(
            prices,
            target.provider,
            target.model,
            usage,
        )

        if cost.priced and cost.amount is not None:
            cost_amount = cost.amount
            response.headers["X-Gateway-Cost-USD"] = format_usd(
                cost_amount
            )

            # Settle the final serving model once, independently of usage logging.
            await record_spend(request, api_key, cost_amount)

    # Queue the settled usage without waiting for a database write.
    if ctx is not None:
        try:
            record = build_record(
                ctx,
                status="ok",
                provider=target.provider,
                model=target.model,
                fallbacks=fallbacks,
                usage=usage,
                cost=cost_amount,
            )

            submit(
                request.app.state,
                ctx,
                record,
            )

        except Exception as exc:
            logging.getLogger("gateway.usage").error(
                "usage_record_submission_failed",
                extra={
                    "error_type": type(exc).__name__,
                },
            )

    if lookup is not None and lookup.key is not None and fallbacks == 0:
        stored = await store_after_miss(
            cache, lookup, rules, response, result,
            target.provider, target.model, usage.source,
            semantic_context=sem.context if sem is not None else None,
        )
        if stored and semantic is not None and sem is not None:
            await semantic.index(sem, lookup.key, cache.effective_ttl(rules))

    return result
