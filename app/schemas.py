from typing import Literal, Optional, Union

from pydantic import BaseModel, Field, model_serializer, model_validator


# ---------- Request ----------
class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: Union[str, list, None] = None
    name: Optional[str] = None


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    temperature: Optional[float] = Field(default=None, ge=0, le=2)
    top_p: Optional[float] = Field(default=None, ge=0, le=1)
    max_tokens: Optional[int] = Field(default=None, gt=0)
    stream: bool = False
    stop: Union[str, list[str], None] = None
    n: int = 1
    user: Optional[str] = None


# ---------- Response ----------
class PromptTokensDetails(BaseModel):
    cached_tokens: int | None = Field(
        default=None,
        ge=0,
        strict=True,
    )


class Usage(BaseModel):
    prompt_tokens: int = Field(default=0, ge=0, strict=True)
    completion_tokens: int = Field(default=0, ge=0, strict=True)
    total_tokens: int = Field(default=0, ge=0, strict=True)
    prompt_tokens_details: PromptTokensDetails | None = None

    @model_validator(mode="after")
    def validate_cached_tokens(self):
        details = self.prompt_tokens_details

        if details is not None and details.cached_tokens is not None:
            if details.cached_tokens > self.prompt_tokens:
                raise ValueError(
                    "Cached tokens cannot exceed prompt tokens"
                )

        return self

    @model_serializer(mode="wrap")
    def serialize_usage(self, handler):
        data = handler(self)

        if self.prompt_tokens_details is None:
            data.pop("prompt_tokens_details", None)

        return data


class ResponseMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: Optional[str] = None


class Choice(BaseModel):
    index: int = 0
    message: ResponseMessage
    finish_reason: Optional[str] = None


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[Choice]
    usage: Usage = Field(default_factory=Usage)


# ---------- Streaming chunk (used from Day 4) ----------
class DeltaMessage(BaseModel):
    role: Optional[str] = None
    content: Optional[str] = None


class StreamChoice(BaseModel):
    index: int = 0
    delta: DeltaMessage
    finish_reason: Optional[str] = None


class ChatCompletionChunk(BaseModel):
    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: list[StreamChoice]
    usage: Optional[Usage] = None

# ---------- Errors (standardized further in Week 2) ----------
class ErrorBody(BaseModel):
    message: str
    type: str
    code: Optional[str] = None


class ErrorResponse(BaseModel):
    error: ErrorBody
