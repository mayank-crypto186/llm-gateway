from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.providers.base import ProviderError
from app.providers.groq import GroqProvider
from app.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ErrorBody,
    ErrorResponse,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.groq = GroqProvider()
    yield
    await app.state.groq.aclose()


app = FastAPI(title="LLM Gateway", version="0.1.0", lifespan=lifespan)


@app.exception_handler(ProviderError)
async def provider_error_handler(request: Request, exc: ProviderError):
    body = ErrorResponse(
        error=ErrorBody(message=exc.message, type="provider_error", code=exc.code)
    )
    return JSONResponse(status_code=exc.status_code, content=body.model_dump())


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(req: ChatCompletionRequest, request: Request):
    if req.stream:
        raise ProviderError(
            501, "streaming_not_implemented", "Streaming comes on Day 4", False
        )
    # Hard-wired to Groq for now. Day 3 adds Gemini and the router picks later.
    return await request.app.state.groq.chat(req)