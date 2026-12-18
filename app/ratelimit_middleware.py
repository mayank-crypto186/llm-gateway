"""Attach quota headers at response start, including for SSE and gateway errors."""

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send


class RateLimitHeadersMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_quota(message: Message) -> None:
            if message["type"] == "http.response.start":
                decision = scope.get("state", {}).get("rate_limit")
                if decision is not None:
                    headers = MutableHeaders(scope=message)
                    if decision.remaining is None:
                        for name in ("X-RateLimit-Limit", "X-RateLimit-Remaining", "X-RateLimit-Reset"):
                            if name in headers:
                                del headers[name]
                    else:
                        headers["X-RateLimit-Limit"] = str(decision.limit)
                        headers["X-RateLimit-Remaining"] = str(decision.remaining)
                        headers["X-RateLimit-Reset"] = str(decision.reset_after_s)
            await send(message)

        await self.app(scope, receive, send_with_quota)
