
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.db import lifespan as db_lifespan
from app.errors import register_error_handlers
from app.providers.base import ProviderError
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
        app.state.groq = GroqProvider()
        try:
            yield
        finally:
            await app.state.groq.aclose()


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


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post(
    "/v1/chat/completions",
    response_model=ChatCompletionResponse,
)
async def chat_completions(req: ChatCompletionRequest, request: Request):
    if req.stream:
        raise ProviderError(
            501,
            "streaming_not_implemented",
            "Streaming comes on Day 4",
            False,
        )

    return await request.app.state.groq.chat(req)
