
import math
from contextlib import AsyncExitStack, asynccontextmanager
from redis.asyncio import Redis
from app.config import settings
from fastapi import Depends, FastAPI, Request, Response
from fastapi.responses import JSONResponse

from app.provider_health import HealthTracker
from app.routes_status import router as status_router
from app.auth import ApiKey, require_api_key
from app.streaming import stream_response
from app.logging_setup import setup_logging
from app.middleware import RequestIDMiddleware
from app.db import lifespan as db_lifespan
from app.errors import register_error_handlers
from app.providers.base import ProviderError
from app.providers.gemini import GeminiProvider
from app.providers.groq import GroqProvider
from app.resilience import call_with_fallback
from app.router import load_router
from app.tokens import apply_usage, start_encoder_loading
from app.pricing import calculate_cost, format_usd, load_prices, log_unpriced
from app.routes_models import router as models_router
from app.schemas import ChatCompletionRequest, ChatCompletionResponse

from app.breaker import InMemoryBreakerStore
from app.breaker_store import FailOpenBreakerStore, RedisBreakerStore


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with AsyncExitStack() as stack:

        await stack.enter_async_context(
            db_lifespan(app)
        )

        if settings.redis_url:
            redis = Redis.from_url(
                settings.redis_url,
                decode_responses=True,
                socket_connect_timeout=0.5,
                socket_timeout=0.5,
                health_check_interval=30,
            )

            stack.push_async_callback(redis.aclose)

            app.state.redis = redis

            if hasattr(redis, "register_script"):
                app.state.breaker_store = FailOpenBreakerStore(
                    RedisBreakerStore(redis)
                )

        elif settings.breaker_enabled:
            app.state.breaker_store = InMemoryBreakerStore()

        groq = GroqProvider()
        stack.push_async_callback(groq.aclose)

        gemini = GeminiProvider()
        stack.push_async_callback(gemini.aclose)

        app.state.providers = {
            "groq": groq,
            "gemini": gemini,
        }

        app.state.router = load_router(
            set(app.state.providers)
        )

        app.state.prices = load_prices(
            set(app.state.providers)
        )

        log_unpriced(
            app.state.prices,
            app.state.router,
        )

        start_encoder_loading()

        yield

app = FastAPI(
    title="LLM Gateway",
    version="0.2.0",
    lifespan=lifespan,
)

app.state.health = HealthTracker()

setup_logging()
app.add_middleware(RequestIDMiddleware)

register_error_handlers(app)
app.include_router(models_router)
app.include_router(status_router)


@app.exception_handler(ProviderError)
async def provider_error_handler(request: Request, exc: ProviderError):
    headers = {}
    if exc.code == "provider_circuit_open" and exc.retry_after is not None:
        headers["Retry-After"] = str(max(1, math.ceil(exc.retry_after)))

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
    _: ApiKey = Depends(require_api_key),
):
    providers = request.app.state.providers
    targets = request.app.state.router.resolve(req.model)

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
    )

    async def tracked_chat(target):
        async with request.app.state.health.track(target.provider):
            return await providers[target.provider].chat(
                req.model_copy(update={"model": target.model})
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
    usage = apply_usage(req.messages, result, target.provider, target.model)
    response.headers["X-Gateway-Usage-Source"] = usage.source
    prices = getattr(request.app.state, "prices", None)
    if prices is not None:
        cost = calculate_cost(prices, target.provider, target.model, usage)
        if cost.priced:
            response.headers["X-Gateway-Cost-USD"] = format_usd(cost.amount)
    return result