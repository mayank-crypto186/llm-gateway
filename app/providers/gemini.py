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


def _invalid_completion_response() -> ProviderError:
    """Normalize malformed Gemini completion responses."""
    return ProviderError(
        502,
        "provider_error",
        "Gemini returned an invalid completion response",
        False,
        provider="gemini",
    )


def parse_response(
    data: object,
    model: str,
) -> ChatCompletionResponse:
    """Translate a validated Gemini response into OpenAI format."""

    if not isinstance(data, dict):
        raise _invalid_completion_response()

    # Missing candidates are valid for blocked or empty responses.
    candidates = data.get("candidates", [])

    if not isinstance(candidates, list):
        raise _invalid_completion_response()

    feedback = data.get("promptFeedback", {})

    if not isinstance(feedback, dict):
        raise _invalid_completion_response()

    block = feedback.get("blockReason")

    if block is not None and not isinstance(block, str):
        raise _invalid_completion_response()

    if not candidates:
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

    if any(not isinstance(item, dict) for item in candidates):
        raise _invalid_completion_response()

    cand = candidates[0]

    # Finish-only candidates can omit content and parts.
    content = cand.get("content", {})

    if not isinstance(content, dict):
        raise _invalid_completion_response()

    parts = content.get("parts", [])

    if not isinstance(parts, list):
        raise _invalid_completion_response()

    text_parts = []

    for part in parts:
        if not isinstance(part, dict):
            raise _invalid_completion_response()

        thought = part.get("thought", False)

        if not isinstance(thought, bool):
            raise _invalid_completion_response()

        part_text = part.get("text", "")

        if not isinstance(part_text, str):
            raise _invalid_completion_response()

        # Ignore thought and non-text parts.
        if not thought:
            text_parts.append(part_text)

    text = "".join(text_parts)

    finish_reason = cand.get("finishReason", "STOP")

    if not isinstance(finish_reason, str):
        raise _invalid_completion_response()

    finish = FINISH_REASON_MAP.get(
        finish_reason,
        "stop",
    )

    meta = data.get("usageMetadata", {})
    if meta is None:
        raise _invalid_completion_response()
    try:
        usage = usage_from_metadata(meta)
    except ValueError as exc:
        raise _invalid_completion_response() from exc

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
        usage=usage or Usage(),
    )


def usage_from_metadata(meta) -> Usage | None:
    """Return usable Gemini counts, or None to request text estimation."""
    if meta is None:
        return None

    if not isinstance(meta, dict):
        raise ValueError("Invalid Gemini usage metadata")

    for field in (
        "promptTokenCount", "totalTokenCount", "candidatesTokenCount",
        "thoughtsTokenCount", "toolUsePromptTokenCount", "cachedContentTokenCount",
    ):
        if field in meta and (
            type(meta[field]) is not int or meta[field] < 0
        ):
            raise ValueError("Invalid Gemini usage token counts")

    prompt = meta.get("promptTokenCount")
    total = meta.get("totalTokenCount")
    cached = meta.get("cachedContentTokenCount")
    if cached is not None and cached > (prompt or 0):
        raise ValueError("Invalid Gemini cached token count")

    # Cached tokens already belong to the prompt. A reported total may
    # include thinking tokens even when the breakdown omits them.
    candidates = meta.get("candidatesTokenCount")
    # Tool-use prompts are additional input, separate from the cached prompt.
    input_tokens = (prompt or 0) + meta.get("toolUsePromptTokenCount", 0)
    subtotal = input_tokens + (candidates or 0) + meta.get("thoughtsTokenCount", 0)
    complete = (prompt is not None and candidates is not None
                and "thoughtsTokenCount" in meta and "toolUsePromptTokenCount" in meta)
    if total is not None and (total < subtotal or (complete and total != subtotal)):
        raise ValueError("Inconsistent Gemini usage token counts")
    if prompt is None:
        return None
    if total is None:
        if candidates is None:
            return None
        total = subtotal

    if prompt == 0 and total == 0:
        return None

    return Usage(
        prompt_tokens=input_tokens,
        completion_tokens=total - input_tokens,
        total_tokens=total,
        prompt_tokens_details=(
            PromptTokensDetails(cached_tokens=cached)
            if cached is not None
            else None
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
            usage: Usage | None = None,
        ) -> ChatCompletionChunk:
            return ChatCompletionChunk(
                id=chunk_id,
                created=created,
                model=req.model,
                choices=[StreamChoice(index=0, delta=delta, finish_reason=finish)],
                usage=usage,
            )

        started = False
        finished = False
        latest_usage: Usage | None = None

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

                        if not isinstance(data, dict):
                            raise ValueError("Invalid Gemini stream event")

                        if "usageMetadata" in data and data["usageMetadata"] is None:
                            raise ValueError("Invalid Gemini usage metadata")

                        event_usage = usage_from_metadata(
                            data.get("usageMetadata")
                        )
                        if event_usage is not None:
                            latest_usage = event_usage

                        candidates = data.get("candidates", [])
                        if not isinstance(candidates, list) or any(
                            not isinstance(candidate, dict) for candidate in candidates
                        ):
                            raise ValueError("Invalid Gemini stream candidates")

                        feedback = data.get("promptFeedback", {})
                        if not isinstance(feedback, dict):
                            raise ValueError("Invalid Gemini prompt feedback")
                        block = feedback.get("blockReason")
                        if block is not None and not isinstance(block, str):
                            raise ValueError("Invalid Gemini block reason")

                        if not candidates:

                            if block:
                                raise ProviderError(
                                    400,
                                    "content_blocked",
                                    f"Prompt blocked by provider: {block}",
                                    False,
                                    self.name,
                                )

                            # A snapshot alone must not commit a provider before
                            # output. Once started, forward updates even before STOP.
                            if started and event_usage is not None:
                                yield ChatCompletionChunk(
                                    id=chunk_id,
                                    created=created,
                                    model=req.model,
                                    choices=[],
                                    usage=event_usage,
                                )

                            continue

                        # Validate candidate fields before yielding even the
                        # role chunk, so malformed first events are HTTP errors.
                        cand = candidates[0]
                        content = cand.get("content", {})
                        if not isinstance(content, dict):
                            raise ValueError("Invalid Gemini stream content")
                        parts = content.get("parts", [])
                        if not isinstance(parts, list):
                            raise ValueError("Invalid Gemini stream parts")

                        text_parts = []
                        for part in parts:
                            if not isinstance(part, dict):
                                raise ValueError("Invalid Gemini stream part")
                            part_text = part.get("text", "")
                            thought = part.get("thought", False)
                            if not isinstance(part_text, str) or not isinstance(thought, bool):
                                raise ValueError("Invalid Gemini stream text")
                            if not thought:
                                text_parts.append(part_text)

                        reason = cand.get("finishReason")
                        if reason is not None and not isinstance(reason, str):
                            raise ValueError("Invalid Gemini stream finish reason")

                        text = "".join(text_parts)

                        # A single event can produce role, text and finish chunks.
                        # Any send can disconnect, so carry the cumulative snapshot
                        # from the first yield. SSE accounting replaces, never sums.
                        if not started:
                            started = True
                            yield make(DeltaMessage(role="assistant"), usage=latest_usage)
                        elif not text and not reason and event_usage is not None:
                            yield ChatCompletionChunk(
                                id=chunk_id, created=created, model=req.model,
                                choices=[], usage=event_usage,
                            )

                        if text:
                            yield make(
                                DeltaMessage(
                                    content=text
                                ),
                                usage=latest_usage,
                            )

                        if reason:
                            finished = True

                            yield make(
                                DeltaMessage(),
                                FINISH_REASON_MAP.get(
                                    reason,
                                    "stop",
                                ),
                                usage=latest_usage,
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
                "Unreadable stream data",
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
