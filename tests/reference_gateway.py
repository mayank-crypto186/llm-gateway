"""A minimal REFERENCE gateway showing the retry behavior the tests in test_retries.py expect.

Purpose: (1) lets the tests run and pass today, which proves the tests themselves are correct;
(2) acts as a spec for Person A's real retry logic. Once Person A's retries are merged, switch
tests/helpers/gateway_factory.py to build the real app, and the same tests become acceptance tests.
This file is not part of the product.
"""
import asyncio
import random

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

RETRYABLE_STATUSES = {429, 500, 502, 503, 504}


def create_reference_app(provider_url: str, max_attempts: int = 3, base_delay: float = 0.05,
                         max_delay: float = 0.5, timeout: float = 0.5) -> FastAPI:
    app = FastAPI()

    def backoff(attempt: int, retry_after: float | None) -> float:
        delay = random.uniform(0, min(max_delay, base_delay * (2 ** attempt)))  # exponential, full jitter
        return max(delay, retry_after) if retry_after is not None else delay

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        payload = await request.json()
        stream = bool(payload.get("stream"))
        last_error = (502, "upstream_unavailable")
        client = httpx.AsyncClient(timeout=timeout)
        try:
            for attempt in range(max_attempts):
                retry_after = None
                try:
                    req = client.build_request("POST", provider_url + "/v1/chat/completions", json=payload)
                    resp = await client.send(req, stream=True)
                except (httpx.TimeoutException, httpx.TransportError):
                    last_error = (504, "upstream_timeout")
                else:
                    if resp.status_code == 200:
                        if not stream:
                            body = await resp.aread()
                            await resp.aclose()
                            await client.aclose()
                            return JSONResponse(content=__import__("json").loads(body))

                        async def relay(resp=resp, client=client):
                            try:
                                async for chunk in resp.aiter_raw():
                                    yield chunk
                            finally:
                                await resp.aclose()
                                await client.aclose()

                        return StreamingResponse(relay(), media_type="text/event-stream")
                    status = resp.status_code
                    if "retry-after" in resp.headers:
                        retry_after = float(resp.headers["retry-after"])
                    await resp.aclose()
                    if status not in RETRYABLE_STATUSES:
                        await client.aclose()
                        return JSONResponse(status_code=status, content={"error": {"message": "upstream rejected request", "code": str(status)}})
                    last_error = (502, "upstream_unavailable")
                if attempt < max_attempts - 1:
                    await asyncio.sleep(backoff(attempt, retry_after))
        finally:
            pass
        await client.aclose()
        status, code = last_error
        return JSONResponse(status_code=status, content={"error": {"message": "provider failed after retries", "code": code}})

    return app
