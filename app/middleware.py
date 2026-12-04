"""Request-ID middleware (pure ASGI).

Written as pure ASGI instead of BaseHTTPMiddleware on purpose: BaseHTTPMiddleware
can interfere with streaming (SSE) responses, which the gateway relies on.

- Uses the client's X-Request-ID if it looks safe, otherwise generates one.
- Puts the ID in a contextvar so every log line carries it.
- Echoes it back in the X-Request-ID response header.
- Logs one access line per request with method, path, status and duration.
"""
import logging
import re
import time
import uuid

from starlette.datastructures import Headers, MutableHeaders

from app.logging_setup import request_id_var

HEADER = "x-request-id"
_SAFE_ID = re.compile(r"^[A-Za-z0-9._-]{8,64}$")
log = logging.getLogger("gateway.access")


class RequestIDMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming = Headers(scope=scope).get(HEADER, "")
        request_id = incoming if _SAFE_ID.match(incoming) else uuid.uuid4().hex
        token = request_id_var.set(request_id)
        start = time.perf_counter()
        status_holder = {"status": 500}

        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                status_holder["status"] = message["status"]
                MutableHeaders(scope=message)["X-Request-ID"] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            log.info(
                "request",
                extra={
                    "method": scope["method"],
                    "path": scope["path"],
                    "status": status_holder["status"],
                    "duration_ms": round((time.perf_counter() - start) * 1000, 2),
                },
            )
            request_id_var.reset(token)
