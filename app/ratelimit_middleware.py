"""Attach quota headers at response start, including for SSE and gateway errors."""

from decimal import Decimal, ROUND_DOWN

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
                state = scope.get("state", {})
                decision = state.get("rate_limit")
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
                budget = state.get("budget")
                if budget is not None:
                    headers = MutableHeaders(scope=message)
                    for name, amount in (
                        ("X-Budget-Daily-Remaining", budget.daily_remaining),
                        ("X-Budget-Monthly-Remaining", budget.monthly_remaining),
                    ):
                        if amount is not None:
                            headers[name] = format(amount.quantize(Decimal("0.000001"), rounding=ROUND_DOWN), "f")
                        elif name in headers:
                            del headers[name]
            await send(message)

        await self.app(scope, receive, send_with_quota)
