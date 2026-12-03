"""GET /v1/models - OpenAI-compatible model list.

The list is static for now. In Week 2 Person A's fallback config (model groups)
becomes the source of truth and this reads from it.
"""
from fastapi import APIRouter, Depends

from app.auth import ApiKey, require_api_key

router = APIRouter()

# (model id exposed by the gateway, provider that owns it)
MODELS = [
    ("llama-3.3-70b-versatile", "groq"),
    ("llama-3.1-8b-instant", "groq"),
    ("gemini-2.0-flash", "google"),
]


@router.get("/v1/models")
async def list_models(_: ApiKey = Depends(require_api_key)):
    return {
        "object": "list",
        "data": [
            {"id": model_id, "object": "model", "created": 0, "owned_by": owner}
            for model_id, owner in MODELS
        ],
    }
