import json
import time
import uuid

import httpx

from app.config import settings
from app.providers.base import (
    Provider,
    ProviderError,
    error_from_httpx,
    error_from_status,
    extract_error_message,
    iter_response_lines,
    make_timeout,
    parse_retry_after,
)
from app.schemas import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    Choice,
    DeltaMessage,
    PromptTokensDetails,
    ResponseMessage,
    StreamChoice,
    Usage,
)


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
    """Return the text of an OpenAI message content value."""

    if content is None:
        return ""

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        texts = []

        for i, part in enumerate(content):
            part_type = (
                part.get("type")
                if isinstance(part, dict)
                else None
            )

            if part_type != "text" or not isinstance(
                part.get("text"), str
            ):
                raise ProviderError(
                    400,
                    "unsupported_content",
                    f"Content part {i} (type={part_type!r}) "
                    "is not supported by the Gemini adapter; "
                    "only text parts are supported",
                    False,
                    provider="gemini",
                )

            texts.append(part["text"])

        return "\n".join(texts)

    raise ProviderError(
        400,
        "unsupported_content",
        "Message content must be a string or a list of text parts",
        False,
        provider="gemini",
    )


def build_payload(req: ChatCompletionRequest) -> dict:
    """Translate an OpenAI-format request into Gemini's request body."""

    system_parts = []
    contents = []

    for i, m in enumerate(req.messages):
        if m.role not in SUPPORTED_ROLES:
            raise ProviderError(
                400,
                "unsupported_message_role",
                f"Message {i} has role {m.role!r}, which is not "
                "supported by the Gemini adapter "
                "(tool messages are not supported yet)",
                False,
                provider="gemini",
            )

        text = _text_of(m.content)

        if m.role == "system":
            system_parts.append({"text": text})

        elif m.role == "assistant":
            contents.append(
                {
                    "role": "model",
                    "parts": [{"text": text}],
                }
            )

        else:
            contents.append(
                {
                    "role": "user",
                    "parts": [{"text": text}],
                }
            )

    payload: dict = {"contents": contents}

    if system_parts:
        payload["systemInstruction"] = {
            "parts": system_parts
        }

    gen: dict = {}

    if req.temperature is not None:
        gen["temperature"] = req.temperature

    if req.top_p is not None:
        gen["topP"] = req.top_p

    if req.max_tokens is not None:
        gen["maxOutputTokens"] = req.max_tokens

    if req.stop is not None:
        gen["stopSequences"] = (
            [req.stop]
            if isinstance(req.stop, str)
            else req.stop
        )

    if gen:
        payload["generationConfig"] = gen

    return payload


def parse_response(
    data: dict,
    model: str,
) -> ChatCompletionResponse:
    """Translate a Gemini response into the OpenAI format."""

    candidates = data.get("candidates") or []

    if not candidates:
        block = (
            data.get("promptFeedback") or {}
        ).get("blockReason")

        if block:
            raise ProviderError(
                400,
                "content_blocked",
                f"Prompt blocked by provider: {block}",
                False,
                provider="gemini",
            )

        raise ProviderError(
            502,
            "empty_response",
            "Provider returned no candidates",
            False,
            provider="gemini",
        )

    cand = candidates[0]

    parts = (
        cand.get("content") or {}
    ).get("parts") or []

    # Ignore thought parts while preserving reported token usage.
    text = "".join(
        p.get("text", "")
        for p in parts
        if not p.get("thought")
    )

    finish = FINISH_REASON_MAP.get(
        cand.get("finishReason", "STOP"),
        "stop",
    )

    # Provider-reported token usage.
    meta = data.get("usageMetadata") or {}

    prompt_tokens = meta.get(
        "promptTokenCount",
        0,
    )

    total_tokens = meta.get(
        "totalTokenCount",
        prompt_tokens,
    )

    # Gemini includes cached input tokens inside promptTokenCount.
    # Preserve the cached subset for discounted cost calculation.
    cached_tokens = meta.get(
        "cachedContentTokenCount"
    )

    details = (
        PromptTokensDetails(
            cached_tokens=cached_tokens
        )
        if cached_tokens is not None
        else None
    )

    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex}",
        created=int(time.time()),
        model=model,
        choices=[
            Choice(
                index=0,
                message=ResponseMessage(
                    content=text
                ),
                finish_reason=finish,
            )
        ],
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=max(
                total_tokens - prompt_tokens,
                0,
            ),
            total_tokens=total_tokens,
            prompt_tokens_details=details,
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
        self.api_key = (
            api_key or settings.gemini_api_key
        )

        self.base_url = (
            base_url or settings.gemini_base_url
        ).rstrip("/")

        self.client = (
            client
            or httpx.AsyncClient(
                timeout=make_timeout()
            )
        )

    def _headers(self) -> dict:
        return {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }

    def _to_error(
        self,
        resp: httpx.Response,
    ) -> ProviderError:

        message = extract_error_message(resp)

        # Gemini reports a bad key as a 400 rather than a 401.
        if (
            resp.status_code == 400
            and "api key" in message.lower()
        ):
            return ProviderError(
                502,
                "provider_auth_error",
                message,
                False,
                self.name,
                400,
            )

        return error_from_status(
            self.name,
            resp.status_code,
            message,
            parse_retry_after(resp),
        )

    async def chat(
        self,
        req: ChatCompletionRequest,
    ) -> ChatCompletionResponse:

        if not self.api_key:
            raise ProviderError(
                500,
                "missing_api_key",
                "GEMINI_API_KEY is not set",
                False,
                self.name,
            )

        if req.n != 1:
            raise ProviderError(
                400,
                "unsupported_parameter",
                "Only n=1 is supported",
                False,
                self.name,
            )

        # Validate before touching the network.
        payload = build_payload(req)

        model = req.model.removeprefix(
            "models/"
        )

        url = (
            f"{self.base_url}/models/"
            f"{model}:generateContent"
        )

        try:
            resp = await self.client.post(
                url,
                json=payload,
                headers=self._headers(),
            )

        except httpx.RequestError as e:
            raise error_from_httpx(
                self.name,
                e,
            ) from e

        if resp.status_code != 200:
            raise self._to_error(resp)

        try:
            return parse_response(
                resp.json(),
                req.model,
            )

        except ProviderError:
            # Preserve existing normalized provider errors.
            raise

        except ValueError as e:
            # Includes Pydantic validation errors and malformed JSON.
            raise ProviderError(
                502,
                "provider_error",
                "Gemini returned an invalid completion response",
                False,
                provider=self.name,
            ) from e

    async def stream(
        self,
        req: ChatCompletionRequest,
    ):
        """Yield OpenAI-format chunks from Gemini's SSE stream."""

        if not self.api_key:
            raise ProviderError(
                500,
                "missing_api_key",
                "GEMINI_API_KEY is not set",
                False,
                self.name,
            )

        if req.n != 1:
            raise ProviderError(
                400,
                "unsupported_parameter",
                "Only n=1 is supported",
                False,
                self.name,
            )

        payload = build_payload(req)

        model = req.model.removeprefix(
            "models/"
        )

        url = (
            f"{self.base_url}/models/"
            f"{model}:streamGenerateContent"
        )

        chunk_id = (
            f"chatcmpl-{uuid.uuid4().hex}"
        )

        created = int(time.time())

        def make(
            delta: DeltaMessage,
            finish: str | None = None,
        ) -> ChatCompletionChunk:

            return ChatCompletionChunk(
                id=chunk_id,
                created=created,
                model=req.model,
                choices=[
                    StreamChoice(
                        index=0,
                        delta=delta,
                        finish_reason=finish,
                    )
                ],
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
                timeout=make_timeout(
                    settings.provider_stream_read_timeout
                ),
            ) as resp:

                if resp.status_code != 200:
                    await resp.aread()
                    raise self._to_error(resp)

                lines = iter_response_lines(resp)

                try:
                    async for line in lines:
                        line = line.strip()

                        if not line.startswith("data:"):
                            continue

                        data = json.loads(
                            line[5:].strip()
                        )

                        candidates = (
                            data.get("candidates") or []
                        )

                        if not candidates:
                            block = (
                                data.get("promptFeedback") or {}
                            ).get("blockReason")

                            if block:
                                raise ProviderError(
                                    400,
                                    "content_blocked",
                                    f"Prompt blocked by provider: {block}",
                                    False,
                                    self.name,
                                )

                            continue

                        # Delay the role chunk until actual
                        # provider output is available.
                        if not started:
                            started = True

                            yield make(
                                DeltaMessage(
                                    role="assistant",
                                    content="",
                                )
                            )

                        cand = candidates[0]

                        parts = (
                            cand.get("content") or {}
                        ).get("parts") or []

                        text = "".join(
                            p.get("text", "")
                            for p in parts
                            if not p.get("thought")
                        )

                        if text:
                            yield make(
                                DeltaMessage(
                                    content=text
                                )
                            )

                        reason = cand.get(
                            "finishReason"
                        )

                        if reason:
                            finished = True

                            yield make(
                                DeltaMessage(),
                                FINISH_REASON_MAP.get(
                                    reason,
                                    "stop",
                                ),
                            )

                finally:
                    await lines.aclose()

                if not finished:
                    raise ProviderError(
                        502,
                        "stream_truncated",
                        "Provider stream ended before completion",
                        False,
                        self.name,
                    )

        except httpx.RequestError as e:
            raise error_from_httpx(
                self.name,
                e,
            ) from e

        except ValueError as e:
            raise ProviderError(
                502,
                "invalid_stream_data",
                f"Unreadable stream data: {e}",
                False,
                self.name,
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