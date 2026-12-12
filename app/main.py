from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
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
from app.resilience import call_with_retries
from app.routes_models import router as models_router
from app.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ErrorBody,
    ErrorResponse,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with db_lifespan(app):
        app.state.providers = {"groq": GroqProvider(), "gemini": GeminiProvider()}
        try:
            yield
        finally:
            for provider in app.state.providers.values():
                await provider.aclose()


app = FastAPI(
    title="LLM Gateway",
    version="0.1.0",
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
    return JSONResponse(
        status_code=exc.status_code,
        content=exc.to_dict(),
    )

def pick_provider(request: Request, model: str):
    # Temporary rule: gemini* models go to Gemini, everything else to Groq.
    key = "gemini" if model.lower().startswith("gemini") else "groq"
    return request.app.state.providers[key]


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
    _: ApiKey = Depends(require_api_key),
):
    provider = pick_provider(request, req.model)
    if req.stream:
        return await stream_response(provider, req)
    return await call_with_retries(
        lambda: provider.chat(req), provider=provider.name
    )