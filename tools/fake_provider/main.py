"""Fake LLM provider with failure injection.

Speaks the OpenAI chat-completions format (like Groq and Gemini's OpenAI-compatible API), but you
control how it behaves: latency, error rates, scripted failure sequences, hangs, and streams that
get cut off mid-way. Used for:
  - Week 2: testing retries, fallback and the circuit breaker without real APIs
  - Week 6: a stable, fixed-latency backend for gateway benchmarks

Run:  uvicorn tools.fake_provider.main:app --port 9000
Control it at runtime:
  curl -X POST localhost:9000/_control -H 'content-type: application/json' -d '{"fail_next": 2, "error_status": 503}'
"""
import asyncio
import json
import random
import threading
import time
from dataclasses import asdict, dataclass, field

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

HOLD_RESPONSE_TIMEOUT_SECONDS = 30.0


@dataclass
class Behavior:
    latency_ms: int = 0              # base delay before answering
    jitter_ms: int = 0               # random extra delay, 0..jitter_ms
    error_rate: float = 0.0          # probability (0..1) that a request fails
    error_status: int = 500          # status used for injected failures
    retry_after: int | None = None   # adds a Retry-After header on 429 responses
    fail_next: int = 0               # the next N requests fail with error_status
    script: list = field(default_factory=list)  # outcomes used in order: "ok", "500", "429", "hang"
    hang_seconds: float = 30.0       # how long a "hang" outcome sleeps
    stream_cut_after: int | None = None  # drop the connection after N stream chunks
    stream_chunk_delay_ms: int = 0   # delay between stream chunks
    hold_response: bool = False      # test-only barrier released through the helper
    reply_text: str = "Hello from the fake provider"
    seed: int | None = None          # makes error_rate deterministic


class State:
    def __init__(self):
        self.behavior = Behavior()
        self.rng = random.Random()
        self.request_started = threading.Event()
        self.release_request = threading.Event()
        self.release_request.set()
        self.reset_stats()

    def reset(self):
        self.behavior = Behavior()
        self.rng = random.Random()
        self.request_started.clear()
        self.release_request.set()
        self.reset_stats()

    def reset_stats(self):
        self.total = 0
        self.by_status: dict[str, int] = {}
        self.recent: list[dict] = []

    def record(self, status, latency_ms: float, stream: bool, model: str):
        self.total += 1
        self.by_status[str(status)] = self.by_status.get(str(status), 0) + 1
        self.recent.append({"at": time.time(), "status": status, "latency_ms": round(latency_ms, 1), "stream": stream, "model": model})
        self.recent = self.recent[-50:]


def create_app() -> FastAPI:
    """Build an independent fake provider with its own behavior and statistics."""
    state = State()
    app = FastAPI(title="Fake LLM provider")
    # Keep state discoverable for test helpers while each app owns its own copy.
    app.state.fake_provider = state


# ---------- control plane ----------

    @app.get("/_control")
    async def get_control():
        return {"behavior": asdict(state.behavior),
                "stats": {"total": state.total, "by_status": state.by_status, "recent": state.recent}}


    @app.post("/_control")
    async def set_control(request: Request):
        updates = await request.json()
        valid = set(asdict(state.behavior))
        unknown = set(updates) - valid
        if unknown:
            raise HTTPException(400, f"unknown settings: {sorted(unknown)}")
        for k, v in updates.items():
            setattr(state.behavior, k, v)
        if updates.get("hold_response"):
            state.request_started.clear()
            state.release_request.clear()
        elif "hold_response" in updates:
            state.release_request.set()
        if "seed" in updates:
            state.rng = random.Random(updates["seed"])
        return {"behavior": asdict(state.behavior)}


    @app.post("/_control/reset")
    async def reset_control():
        state.reset()
        return {"status": "reset"}


    @app.get("/health")
    async def health():
        return {"status": "ok"}


# ---------- fake provider API ----------

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": "fake-model", "object": "model", "created": 0, "owned_by": "fake"}]}


    def _decide(request: Request) -> str:
        """Return 'ok', 'hang', or an HTTP status code as a string, for this request."""
        b = state.behavior
        forced = request.headers.get("x-fake-status")
        if forced:
            return forced
        if b.script:
            return str(b.script.pop(0))
        if b.fail_next > 0:
            b.fail_next -= 1
            return str(b.error_status)
        if b.error_rate > 0 and state.rng.random() < b.error_rate:
            return str(b.error_status)
        return "ok"


    def _words(text: str) -> int:
        return len(text.split())


    def _error_response(status: int) -> JSONResponse:
        headers = {}
        if status == 429 and state.behavior.retry_after is not None:
            headers["Retry-After"] = str(state.behavior.retry_after)
        body = {"error": {"message": f"simulated {status} error", "type": "fake_provider_error", "code": str(status)}}
        return JSONResponse(status_code=status, content=body, headers=headers)


    def _chunk(model: str, delta: dict, finish: str | None, usage: dict | None = None) -> str:
        payload = {"id": "chatcmpl-fake", "object": "chat.completion.chunk", "created": int(time.time()),
                   "model": model, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
        if usage:
            payload["usage"] = usage
        return f"data: {json.dumps(payload)}\n\n"


    async def _wait_if_held():
        if state.behavior.hold_response:
            state.request_started.set()
            released = await asyncio.to_thread(
                state.release_request.wait,
                HOLD_RESPONSE_TIMEOUT_SECONDS,
            )
            if not released:
                state.behavior.hold_response = False
                state.release_request.set()
                raise HTTPException(
                    status_code=504,
                    detail="fake provider hold timed out waiting for release",
                )


    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        start = time.perf_counter()
        body = await request.json()
        model = body.get("model", "fake-model")
        stream = bool(body.get("stream"))
        b = state.behavior

        outcome = _decide(request)
        await _wait_if_held()

        if outcome == "hang":
            state.record("hang", 0, stream, model)  # counted when it arrives, not when it finishes
            await asyncio.sleep(b.hang_seconds)
            return JSONResponse(status_code=504, content={"error": {"message": "simulated hang finished"}})

        delay = b.latency_ms + (state.rng.randint(0, b.jitter_ms) if b.jitter_ms else 0)
        hdr_delay = request.headers.get("x-fake-latency-ms")
        if hdr_delay:
            delay = int(hdr_delay)
        if delay:
            await asyncio.sleep(delay / 1000)

        if outcome != "ok":
            status = int(outcome)
            state.record(status, (time.perf_counter() - start) * 1000, stream, model)
            return _error_response(status)

        reply = b.reply_text
        prompt_tokens = sum(_words(str(m.get("content", ""))) for m in body.get("messages", []))
        usage = {"prompt_tokens": prompt_tokens, "completion_tokens": _words(reply),
                 "total_tokens": prompt_tokens + _words(reply)}

        if not stream:
            state.record(200, (time.perf_counter() - start) * 1000, False, model)
            return {"id": "chatcmpl-fake", "object": "chat.completion", "created": int(time.time()), "model": model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                    "usage": usage}

        pieces = [w + " " for w in reply.split()]
        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        cut_after = b.stream_cut_after
        chunk_delay = b.stream_chunk_delay_ms / 1000

        async def gen():
            try:
                yield _chunk(model, {"role": "assistant"}, None)
                for i, piece in enumerate(pieces):
                    if cut_after is not None and i >= cut_after:
                        raise RuntimeError("simulated connection drop mid-stream")
                    if chunk_delay:
                        await asyncio.sleep(chunk_delay)
                    yield _chunk(model, {"content": piece}, None)
                yield _chunk(model, {}, "stop", usage if include_usage else None)
                yield "data: [DONE]\n\n"
            finally:
                pass

        state.record(200, (time.perf_counter() - start) * 1000, True, model)
        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.post("/v1beta/models/{model}:generateContent")
    async def gemini_chat(model: str, request: Request):
        """Minimal Gemini-compatible endpoint for exercising the real adapter."""
        start = time.perf_counter()
        body = await request.json()
        outcome = _decide(request)
        behavior = state.behavior
        await _wait_if_held()

        if outcome == "hang":
            state.record("hang", 0, False, model)
            await asyncio.sleep(behavior.hang_seconds)
            return JSONResponse(status_code=504, content={"error": {"message": "simulated hang finished"}})

        delay = behavior.latency_ms + (state.rng.randint(0, behavior.jitter_ms) if behavior.jitter_ms else 0)
        if delay:
            await asyncio.sleep(delay / 1000)

        if outcome != "ok":
            status = int(outcome)
            state.record(status, (time.perf_counter() - start) * 1000, False, model)
            return _error_response(status)

        prompt_tokens = sum(
            len(part.get("text", "").split())
            for content in body.get("contents", [])
            for part in content.get("parts", [])
        )
        reply = behavior.reply_text
        state.record(200, (time.perf_counter() - start) * 1000, False, model)
        return {
            "candidates": [{
                "content": {"role": "model", "parts": [{"text": reply}]},
                "finishReason": "STOP",
            }],
            "usageMetadata": {
                "promptTokenCount": prompt_tokens,
                "candidatesTokenCount": len(reply.split()),
                "totalTokenCount": prompt_tokens + len(reply.split()),
            },
        }

    @app.post("/v1beta/models/{model}:streamGenerateContent")
    async def gemini_stream(model: str, request: Request):
        """Emit Gemini SSE events so integration tests use GeminiProvider itself."""
        start = time.perf_counter()
        await request.json()
        outcome = _decide(request)
        behavior = state.behavior
        await _wait_if_held()

        if outcome == "hang":
            state.record("hang", 0, True, model)
            await asyncio.sleep(behavior.hang_seconds)
            return JSONResponse(status_code=504, content={"error": {"message": "simulated hang finished"}})

        delay = behavior.latency_ms + (state.rng.randint(0, behavior.jitter_ms) if behavior.jitter_ms else 0)
        if delay:
            await asyncio.sleep(delay / 1000)

        if outcome != "ok":
            status = int(outcome)
            state.record(status, (time.perf_counter() - start) * 1000, True, model)
            return _error_response(status)

        pieces = [word + " " for word in behavior.reply_text.split()]
        cut_after = behavior.stream_cut_after
        chunk_delay = behavior.stream_chunk_delay_ms / 1000

        async def gemini_events():
            yield "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[]}}]}\n\n"
            for index, piece in enumerate(pieces):
                if cut_after is not None and index >= cut_after:
                    raise RuntimeError("simulated connection drop mid-stream")
                if chunk_delay:
                    await asyncio.sleep(chunk_delay)
                event = {"candidates": [{"content": {"parts": [{"text": piece}]}}]}
                yield f"data: {json.dumps(event)}\n\n"
            end = {"candidates": [{"content": {"parts": []}, "finishReason": "STOP"}]}
            yield f"data: {json.dumps(end)}\n\n"

        state.record(200, (time.perf_counter() - start) * 1000, True, model)
        return StreamingResponse(gemini_events(), media_type="text/event-stream")

    return app


app = create_app()
state = app.state.fake_provider  # Backward-compatible access to the default app state.
