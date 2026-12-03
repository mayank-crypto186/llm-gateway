from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse

from app.auth import ApiKey, require_api_key

from app.db import lifespan as db_lifespan
from app.errors import register_error_handlers
from app.providers.base import ProviderError
from app.providers.gemini import GeminiProvider
from app.providers.groq import GroqProvider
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

register_error_handlers(app)
app.include_router(models_router)


@app.exception_handler(ProviderError)
async def provider_error_handler(request: Request, exc: ProviderError):
    body = ErrorResponse(
        error=ErrorBody(
            message=exc.message,
            type="provider_error",
            code=exc.code,
        )
    )
    return JSONResponse(
        status_code=exc.status_code,
        content=body.model_dump(),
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
    if req.stream:
        raise ProviderError(
            501,
            "streaming_not_implemented",
            "Streaming comes on Day 4",
            False,
        )

    return await pick_provider(request, req.model).chat(req)