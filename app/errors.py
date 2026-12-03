"""OpenAI-style error responses, so clients and SDKs can parse gateway errors."""
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


class GatewayError(Exception):
    def __init__(self, status_code: int, message: str, err_type: str, code: str, headers: dict | None = None):
        self.status_code = status_code
        self.message = message
        self.err_type = err_type
        self.code = code
        self.headers = headers or {}


def error_body(message: str, err_type: str, code: str) -> dict:
    return {"error": {"message": message, "type": err_type, "code": code}}


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(GatewayError)
    async def _gateway_error_handler(_: Request, exc: GatewayError):
        return JSONResponse(
            status_code=exc.status_code,
            content=error_body(exc.message, exc.err_type, exc.code),
            headers=exc.headers,
        )
