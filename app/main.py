
import math
from contextlib import asynccontextmanager

from redis.asyncio import Redis
from fastapi import Depends, FastAPI, Request, Response
from fastapi.responses import JSONResponse

from app.config import settings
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
from app.routes_models import router as models_router
from app.breaker import CircuitBreakers, guarded
from app.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with db_lifespan(app):
        redis = None

        if settings.redis_url:
            redis = Redis.from_url(
                settings.redis_url,
                decode_responses=True,
            )
            app.state.redis = redis

        app.state.providers = {
            "groq": GroqProvider(),
            "gemini": GeminiProvider(),
        }
        app.state.router = load_router(set(app.state.providers))

        try:
            yield
        finally:
            for provider in app.state.providers.values():
                await provider.aclose()

            if redis is not None:
                await redis.aclose()


app = FastAPI(
    title="LLM Gateway",
    version="0.1.0",
    lifespan=lifespan,
)

app.state.health = HealthTracker()
app.state.breakers = CircuitBreakers()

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
    breakers = getattr(request.app.state, "breakers", None)

    if req.stream:
        return await stream_response(
            providers,
            targets,
            req,
            request.app.state.health,
            breakers=breakers,
        )

    async def tracked_chat(target):
        async with request.app.state.health.track(target.provider):
            return await providers[target.provider].chat(
                req.model_copy(update={"model": target.model})
            )

    result, target, fallbacks = await call_with_fallback(
        targets,
        guarded(breakers, tracked_chat),
    )

    response.headers["X-Gateway-Provider"] = target.provider
    response.headers["X-Gateway-Model"] = target.model
    response.headers["X-Gateway-Fallbacks"] = str(fallbacks)

    return result
