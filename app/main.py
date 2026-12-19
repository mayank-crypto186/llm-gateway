import logging
import math
import time
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import Depends, FastAPI, Request, Response
from fastapi.responses import JSONResponse
from redis.asyncio import Redis

from app.auth import ApiKey, require_api_key
from app.breaker import InMemoryBreakerStore
from app.breaker_store import FailOpenBreakerStore, RedisBreakerStore
from app.budget import BudgetTracker, FailOpenBudgetTracker, zero_budget_decision
from app.config import settings
from app.db import lifespan as db_lifespan
from app.errors import GatewayError, register_error_handlers
from app.logging_setup import setup_logging
from app.middleware import RequestIDMiddleware
from app.pricing import calculate_cost, format_usd, load_prices, log_unpriced
from app.provider_health import HealthTracker
from app.providers.base import ProviderError
from app.providers.gemini import GeminiProvider
from app.providers.groq import GroqProvider
from app.ratelimit import FailOpenRateLimiter, TokenBucketLimiter
from app.ratelimit_middleware import RateLimitHeadersMiddleware
from app.resilience import call_with_fallback
from app.router import load_router
from app.routes_models import router as models_router
from app.routes_status import router as status_router
from app.schemas import ChatCompletionRequest, ChatCompletionResponse
from app.streaming import stream_response
from app.admin import register_admin, setup_admin
from app.tokens import apply_usage, start_encoder_loading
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


@asynccontextmanager
async def lifespan(app: FastAPI):
    def clear_runtime_state():
        app.state.budget_tracker = None
        app.state.rate_limiter = None
        app.state.breaker_store = None
        app.state.usage_logger = None

        # An absent Redis attribute denotes an unconfigured client.
        if hasattr(app.state, "redis"):
            del app.state.redis

    # Prevent stale runtime references across application lifecycles.
    clear_runtime_state()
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
        groq = GroqProvider()
        cleanup.push_async_callback(groq.aclose)

        gemini = GeminiProvider()
        cleanup.push_async_callback(gemini.aclose)

        app.state.providers = {
            "groq": groq,
            "gemini": gemini,
        }

        # Load model routing configuration.
        app.state.router = load_router(
            set(app.state.providers)
        )

        # Load and validate model pricing configuration.
        app.state.prices = load_prices(
            set(app.state.providers)
        )

        # Warn about routed models without complete pricing.
        log_unpriced(
            app.state.prices,
            app.state.router,
        )

        # Register usage logger cleanup before initialization.
        # AsyncExitStack executes callbacks in reverse registration order,
        # so usage records are flushed before the database pool closes.
        cleanup.push_async_callback(
            stop_usage_logging,
            app,
        )

        await start_usage_logging(app)
        setup_admin(app)

        # Initialize token estimation in the background.
        start_encoder_loading()

        yield


app = FastAPI(
    title="LLM Gateway",
    version="0.2.0",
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

    if exc.code == "provider_circuit_open" and exc.retry_after is not None:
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
    api_key: ApiKey = Depends(require_api_key),
):
    # Create a usage context only when usage logging is available.
    # This also preserves compatibility with test apps that bypass lifespan.
    ctx = None

    if getattr(request.app.state, "usage_logger", None) is not None:
        ctx = UsageContext(
            key_id=str(api_key.id),
            requested_model=req.model,
            started=time.monotonic(),
            request_id=current_request_id(),
            streamed=req.stream,
        )

        request.state.usage_ctx = ctx

    providers = request.app.state.providers
    targets = request.app.state.router.resolve(req.model)

    # Check the authenticated key's budget before either chat path.
    budget = getattr(request.app.state, "budget_tracker", None)
    daily_limit = getattr(api_key, "daily_budget_usd", None)
    monthly_limit = getattr(api_key, "monthly_budget_usd", None)
    decision = None

    if budget is None:
        decision = zero_budget_decision(daily_limit, monthly_limit)
    elif daily_limit is not None or monthly_limit is not None:
        decision = await budget.check(api_key.id, daily_limit, monthly_limit)

    if decision is not None and not decision.allowed:
        unavailable = decision.reason == "unavailable"
        raise GatewayError(
            status_code=503 if unavailable else 429,
            message=(
                "Budget service is temporarily unavailable."
                if unavailable else f"{decision.reason.capitalize()} budget exceeded."
            ),
            err_type="server_error" if unavailable else "rate_limit_error",
            code="budget_unavailable" if unavailable else "budget_exceeded",
            headers={"Retry-After": str(decision.retry_after_s)},
        )

    if req.stream:
        return await stream_response(
            providers,
            targets,
            req,
            request.app.state.health,
            breaker_store=getattr(
                request.app.state,
                "breaker_store",
                None,
            ),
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

    async def tracked_chat(target):
        async with request.app.state.health.track(target.provider):
            return await providers[target.provider].chat(
                req.model_copy(
                    update={"model": target.model}
                )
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
            if budget is not None:
                await budget.record(api_key.id, cost_amount)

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

    return result
