import json
import time
import uuid

import httpx

from app.config import settings
from app.providers.base import Provider, ProviderError
from app.schemas import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    Choice,
    DeltaMessage,
    ResponseMessage,
    StreamChoice,
    Usage,
)

RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}

FINISH_REASON_MAP = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
    "SAFETY": "content_filter",
    "RECITATION": "content_filter",
    "BLOCKLIST": "content_filter",
    "PROHIBITED_CONTENT": "content_filter",
    "SPII": "content_filter",
}

SUPPORTED_ROLES = {"system", "user", "assistant"}


def _text_of(content) -> str:
    """Return the text of an OpenAI message content value.

    Accepts a plain string, None, or a list of {"type": "text", "text": "..."}
    parts. Anything else (images, audio, files, malformed parts) is rejected
    with a clear error instead of being silently dropped.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = []
        for i, part in enumerate(content):
            part_type = part.get("type") if isinstance(part, dict) else None
            if part_type != "text" or not isinstance(part.get("text"), str):
                raise ProviderError(
                    400,
                    "unsupported_content",
                    f"Content part {i} (type={part_type!r}) is not supported by "
                    "the Gemini adapter; only text parts are supported",
                    False,
                )
            texts.append(part["text"])
        return "\n".join(texts)
    raise ProviderError(
        400,
        "unsupported_content",
        "Message content must be a string or a list of text parts",
        False,
    )


def build_payload(req: ChatCompletionRequest) -> dict:
    """Translate an OpenAI-format request into Gemini's generateContent body.

    Raises ProviderError(400) for anything that can't be translated faithfully.
    """
    system_parts = []
    contents = []

    for i, m in enumerate(req.messages):
        if m.role not in SUPPORTED_ROLES:
            raise ProviderError(
                400,
                "unsupported_message_role",
                f"Message {i} has role {m.role!r}, which is not supported by "
                "the Gemini adapter (tool messages are not supported yet)",
                False,
            )
        text = _text_of(m.content)
        if m.role == "system":
            system_parts.append({"text": text})
        elif m.role == "assistant":
            contents.append({"role": "model", "parts": [{"text": text}]})
        else:
            contents.append({"role": "user", "parts": [{"text": text}]})

    payload: dict = {"contents": contents}
    if system_parts:
        payload["systemInstruction"] = {"parts": system_parts}

    gen: dict = {}
    if req.temperature is not None:
        gen["temperature"] = req.temperature
    if req.top_p is not None:
        gen["topP"] = req.top_p
    if req.max_tokens is not None:
        gen["maxOutputTokens"] = req.max_tokens
    if req.stop is not None:
        gen["stopSequences"] = [req.stop] if isinstance(req.stop, str) else req.stop
    if gen:
        payload["generationConfig"] = gen

    return payload


def parse_response(data: dict, model: str) -> ChatCompletionResponse:
    """Translate a Gemini generateContent response into the OpenAI format."""
    candidates = data.get("candidates") or []
    if not candidates:
        block = (data.get("promptFeedback") or {}).get("blockReason")
        if block:
            raise ProviderError(
                400, "content_blocked", f"Prompt blocked by provider: {block}", False
            )
        raise ProviderError(
            502, "empty_response", "Provider returned no candidates", False
        )

    cand = candidates[0]
    parts = (cand.get("content") or {}).get("parts") or []
    # Skip "thought" parts (the model's reasoning); keep only the answer text.
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    finish = FINISH_REASON_MAP.get(cand.get("finishReason", "STOP"), "stop")

    meta = data.get("usageMetadata") or {}
    prompt_tokens = meta.get("promptTokenCount", 0)
    total_tokens = meta.get("totalTokenCount", prompt_tokens)

    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex}",
        created=int(time.time()),
        model=model,
        choices=[
            Choice(
                index=0,
                message=ResponseMessage(content=text),
                finish_reason=finish,
            )
        ],
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=max(total_tokens - prompt_tokens, 0),
            total_tokens=total_tokens,
        ),
    )


class GeminiProvider(Provider):
    name = "gemini"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        client: httpx.AsyncClient | None = None,
    ):
        self.api_key = api_key or settings.gemini_api_key
        self.base_url = (base_url or settings.gemini_base_url).rstrip("/")
        self.client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(30.0, connect=5.0)
        )

    def _headers(self) -> dict:
        return {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }

    @staticmethod
    def _to_error(resp: httpx.Response) -> ProviderError:
        try:
            body = resp.json()
            if isinstance(body, list):
                body = body[0]
            message = body["error"]["message"]
        except Exception:
            message = resp.text[:200] or "Unknown provider error"

        status = resp.status_code
        # Gemini reports a bad key as a 400, not a 401.
        if status in (401, 403) or (status == 400 and "api key" in message.lower()):
            return ProviderError(502, "provider_auth_error", message, False)
        if status == 429:
            return ProviderError(429, "provider_rate_limited", message, True)
        if status >= 500:
            return ProviderError(502, "provider_error", message, True)
        return ProviderError(
            status, "provider_bad_request", message, status in RETRYABLE_STATUS
        )

    async def chat(self, req: ChatCompletionRequest) -> ChatCompletionResponse:
        if not self.api_key:
            raise ProviderError(
                500, "missing_api_key", "GEMINI_API_KEY is not set", False
            )
        if req.n != 1:
            raise ProviderError(
                400, "unsupported_parameter", "Only n=1 is supported", False
            )

        # Validate and translate before touching the network, so unsupported
        # input is rejected with a clear 400 and never reaches the provider.
        payload = build_payload(req)

        model = req.model.removeprefix("models/")
        url = f"{self.base_url}/models/{model}:generateContent"

        try:
            resp = await self.client.post(url, json=payload, headers=self._headers())
        except httpx.TimeoutException as e:
            raise ProviderError(
                504, "provider_timeout", "Provider request timed out", True
            ) from e
        except httpx.RequestError as e:
            raise ProviderError(
                502, "provider_unreachable", f"Could not reach provider: {e}", True
            ) from e

        if resp.status_code != 200:
            raise self._to_error(resp)

        return parse_response(resp.json(), req.model)

    async def stream(self, req: ChatCompletionRequest):
        """Yield OpenAI-format chunks translated from Gemini's SSE stream."""
        if not self.api_key:
            raise ProviderError(
                500, "missing_api_key", "GEMINI_API_KEY is not set", False
            )
        if req.n != 1:
            raise ProviderError(
                400, "unsupported_parameter", "Only n=1 is supported", False
            )

        payload = build_payload(req)  # rejects unsupported input before any request
        model = req.model.removeprefix("models/")
        url = f"{self.base_url}/models/{model}:streamGenerateContent"

        chunk_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())

        def make(delta: DeltaMessage, finish: str | None = None) -> ChatCompletionChunk:
            return ChatCompletionChunk(
                id=chunk_id,
                created=created,
                model=req.model,
                choices=[StreamChoice(index=0, delta=delta, finish_reason=finish)],
            )

        started = False
        finished = False
        try:
            async with self.client.stream(
                "POST",
                url,
                params={"alt": "sse"},
                json=payload,
                headers=self._headers(),
            ) as resp:
                if resp.status_code != 200:
                    await resp.aread()  # body is needed to build the error
                    raise self._to_error(resp)

                async for line in resp.aiter_lines():
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    data = json.loads(line[5:].strip())

                    candidates = data.get("candidates") or []
                    if not candidates:
                        block = (data.get("promptFeedback") or {}).get("blockReason")
                        if block:
                            raise ProviderError(
                                400,
                                "content_blocked",
                                f"Prompt blocked by provider: {block}",
                                False,
                            )
                        continue  # e.g. a metadata-only event

                    # The role chunk is sent only once we know there is real
                    # output, so a blocked prompt still fails with a clean 400.
                    if not started:
                        started = True
                        yield make(DeltaMessage(role="assistant", content=""))

                    cand = candidates[0]
                    parts = (cand.get("content") or {}).get("parts") or []
                    text = "".join(
                        p.get("text", "") for p in parts if not p.get("thought")
                    )
                    if text:
                        yield make(DeltaMessage(content=text))

                    reason = cand.get("finishReason")
                    if reason:
                        finished = True
                        yield make(DeltaMessage(), FINISH_REASON_MAP.get(reason, "stop"))

                if not finished:
                    raise ProviderError(
                        502,
                        "stream_truncated",
                        "Provider stream ended before completion",
                        False,
                    )
        except httpx.TimeoutException as e:
            raise ProviderError(
                504, "provider_timeout", "Provider stream timed out", True
            ) from e
        except httpx.RequestError as e:
            raise ProviderError(
                502, "provider_unreachable", f"Provider stream failed: {e}", True
            ) from e
        except ValueError as e:
            raise ProviderError(
                502, "invalid_stream_data", f"Unreadable stream data: {e}", False
            ) from e

    async def health(self) -> bool:
        try:
            resp = await self.client.get(
                f"{self.base_url}/models",
                params={"pageSize": 1},
                headers=self._headers(),
                timeout=5.0,
            )
            return resp.status_code == 200
        except httpx.RequestError:
            return False

    async def aclose(self) -> None:
        await self.client.aclose()