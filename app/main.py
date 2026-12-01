from fastapi import FastAPI

from app.schemas import ChatCompletionRequest

app = FastAPI(title="LLM Gateway", version="0.1.0")


@app.get("/health")
async def health():
    return {"status": "ok"}


# Temporary stub: only proves the request models validate correctly.
# It gets replaced with the real proxy logic on Day 2.
@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest):
    return {"echo_model": req.model, "n_messages": len(req.messages)}