"""GET /v1/models - OpenAI-compatible model list."""

from fastapi import APIRouter, Depends, Request

from app.auth import ApiKey
from app.ratelimit_deps import require_rate_limited_key

router = APIRouter()


@router.get("/v1/models")
async def list_models(
    request: Request,
    _: ApiKey = Depends(require_rate_limited_key),
):
    model_router = request.app.state.router

    return {
        "object": "list",
        "data": [
            {
                "id": name,
                "object": "model",
                "created": 0,
                "owned_by": model_router.models.get(name, "gateway"),
            }
            for name in model_router.names()
        ],
    }
