import logging
import sys
import types

import pytest

from app import tokens
from app.schemas import (
    ChatCompletionResponse,
    ChatMessage,
    Choice,
    ResponseMessage,
    Usage,
)


class FakeEncoder:
    """One token per whitespace-separated word. Accepts tiktoken's keyword arguments."""

    def __init__(self):
        self.kwargs = None

    def encode(self, text, **kwargs):
        self.kwargs = kwargs
        return text.split()


@pytest.fixture(autouse=True)
def clean_encoder_state():
    tokens._reset_for_tests()
    yield
    tokens._reset_for_tests()


@pytest.fixture
def fake_encoder(monkeypatch):
    encoder = FakeEncoder()
    monkeypatch.setattr(tokens, "_get_encoder", lambda: encoder)
    return encoder


def response(content="hello world", usage=None) -> ChatCompletionResponse:
    return ChatCompletionResponse(
        id="x",
        created=1,
        model="m",
        choices=[
            Choice(message=ResponseMessage(content=content), finish_reason="stop")
        ],
        usage=usage if usage is not None else Usage(),
    )


# ---------- counting text ----------
def test_heuristic_is_about_four_utf8_bytes_per_token():
    assert tokens.heuristic_token_count("") == 0
    assert tokens.heuristic_token_count("abcd") == 1
    assert tokens.heuristic_token_count("abcde") == 2
    assert tokens.heuristic_token_count("é" * 4) == 2  # 8 bytes


def test_count_uses_the_encoder_when_loaded(fake_encoder):
    assert tokens.count_text_tokens("hello big world") == 3
    assert tokens.count_text_tokens("") == 0
    assert tokens.count_text_tokens(None) == 0


def test_count_falls_back_to_the_heuristic_without_an_encoder():
    assert tokens.count_text_tokens("abcd" * 4) == 4


def test_encoder_errors_fall_back_to_the_heuristic(monkeypatch):
    class Broken:
        def encode(self, text, **kwargs):
            raise ValueError("boom")

    monkeypatch.setattr(tokens, "_get_encoder", lambda: Broken())
    assert tokens.count_text_tokens("abcdefgh") == 2


def test_special_token_strings_are_counted_not_rejected(fake_encoder):
    tokens.count_text_tokens("text with <|endoftext|> inside")
    assert fake_encoder.kwargs == {"disallowed_special": ()}


# ---------- estimating a prompt ----------
def test_prompt_estimate_includes_chat_format_overhead(fake_encoder):
    messages = [
        ChatMessage(role="system", content="be brief"),
        ChatMessage(role="user", content="hi there friend"),
    ]
    # (3 + 1 role + 2 content) + (3 + 1 role + 3 content) + 3 reply priming
    assert tokens.estimate_prompt_tokens(messages) == 16


def test_a_name_adds_its_tokens_plus_one(fake_encoder):
    messages = [ChatMessage(role="user", content="hi", name="bob")]
    # 3 + 1 role + 1 content + (1 name + 1) + 3 priming
    assert tokens.estimate_prompt_tokens(messages) == 10


def test_only_text_parts_of_list_content_are_counted(fake_encoder):
    messages = [
        ChatMessage(
            role="user",
            content=[
                {"type": "text", "text": "a b"},
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
            ],
        )
    ]
    assert tokens.estimate_prompt_tokens(messages) == 3 + 1 + 2 + 3


def test_missing_content_counts_only_the_overhead(fake_encoder):
    assert tokens.estimate_prompt_tokens([ChatMessage(role="user", content=None)]) == 7


def test_plain_dict_messages_are_accepted(fake_encoder):
    assert tokens.estimate_prompt_tokens([{"role": "user", "content": "hi"}]) == 3 + 1 + 1 + 3


def test_empty_prompt_still_has_reply_priming(fake_encoder):
    assert tokens.estimate_prompt_tokens([]) == 3


# ---------- provider usage versus estimates ----------
def test_provider_usage_is_used_as_reported():
    usage = tokens.resolve_usage(
        Usage(prompt_tokens=11, completion_tokens=5, total_tokens=16), [], "ignored"
    )
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (11, 5, 16)
    assert usage.source == "provider"


def test_missing_total_is_filled_from_the_parts():
    usage = tokens.resolve_usage(Usage(prompt_tokens=4, completion_tokens=6), [], "")
    assert (usage.total_tokens, usage.source) == (10, "provider")


def test_thinking_tokens_inside_the_completion_count_are_kept():
    # Gemini reports completion = total - prompt, which includes thinking tokens.
    usage = tokens.resolve_usage(
        Usage(prompt_tokens=14, completion_tokens=362, total_tokens=376), [], "one sentence"
    )
    assert usage.completion_tokens == 362


@pytest.mark.parametrize("prompt,completion", [(0, 7), (7, 0)])
def test_explicit_zero_component_is_billable(prompt, completion):
    reported = Usage(prompt_tokens=prompt, completion_tokens=completion, total_tokens=7)
    resolved = tokens.resolve_usage(reported, [], "ignored")
    assert resolved.source == "provider"
    assert (resolved.prompt_tokens, resolved.completion_tokens) == (prompt, completion)


@pytest.mark.parametrize("missing", [
    None, Usage(), Usage(total_tokens=100),
    Usage(prompt_tokens=10, total_tokens=10),
    Usage(completion_tokens=10, total_tokens=10),
    Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
    Usage(prompt_tokens=4, completion_tokens=6, total_tokens=7),
    Usage(prompt_tokens=4, completion_tokens=6, total_tokens=0),
])
def test_no_provider_usage_is_estimated(fake_encoder, missing):
    messages = [ChatMessage(role="user", content="hi")]
    usage = tokens.resolve_usage(missing, messages, "hello there friend")
    assert usage.source == "estimated"
    assert usage.prompt_tokens == 3 + 1 + 1 + 3
    assert usage.completion_tokens == 3
    assert usage.total_tokens == usage.prompt_tokens + usage.completion_tokens


def test_completion_text_joins_all_choices():
    r = response("one")
    r.choices.append(Choice(index=1, message=ResponseMessage(content="two")))
    assert tokens.completion_text(r) == "onetwo"


def test_to_usage_round_trips():
    usage = tokens.TokenUsage(3, 4, 7, "provider").to_usage()
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (3, 4, 7)


# ---------- apply_usage: fills, keeps and logs ----------
def test_apply_usage_fills_in_an_estimate_when_the_provider_sent_none(caplog):
    caplog.set_level(logging.INFO, logger="gateway.usage")

    r = response("Hello there friend")
    usage = tokens.apply_usage(
        [ChatMessage(role="user", content="hi")],
        r,
        "gemini",
        "gem-x",
    )

    assert (
        r.usage.prompt_tokens,
        r.usage.completion_tokens,
        r.usage.total_tokens,
    ) == (8, 5, 13)

    assert usage.source == "estimated"

    record = next(
        r for r in caplog.records
        if r.name == "gateway.usage" and r.getMessage() == "usage"
    )

    assert record.provider == "gemini"
    assert record.model == "gem-x"
    assert record.prompt_tokens == 8
    assert record.completion_tokens == 5
    assert record.total_tokens == 13
    assert record.source == "estimated"

def test_apply_usage_keeps_provider_numbers(caplog):
    caplog.set_level(logging.INFO, logger="gateway.usage")

    r = response(
        "hi",
        Usage(prompt_tokens=5, completion_tokens=2, total_tokens=7),
    )

    usage = tokens.apply_usage(
        [ChatMessage(role="user", content="hi")],
        r,
        "groq",
        "llama-x",
    )

    assert (
        r.usage.prompt_tokens,
        r.usage.completion_tokens,
        r.usage.total_tokens,
    ) == (5, 2, 7)

    assert usage.source == "provider"

    record = next(
        r for r in caplog.records
        if r.name == "gateway.usage" and r.getMessage() == "usage"
    )

    assert record.provider == "groq"
    assert record.model == "llama-x"
    assert record.prompt_tokens == 5
    assert record.completion_tokens == 2
    assert record.total_tokens == 7
    assert record.source == "provider"

def test_usage_log_never_contains_message_content(caplog):
    caplog.set_level(logging.INFO, logger="gateway.usage")

    r = response("the secret answer")

    tokens.apply_usage(
        [ChatMessage(role="user", content="my secret prompt")],
        r,
        "p",
        "m",
    )

    records = [
        record for record in caplog.records
        if record.name == "gateway.usage"
        and record.getMessage() == "usage"
    ]

    assert records

    for record in records:
        assert "my secret prompt" not in str(record.__dict__)
        assert "the secret answer" not in str(record.__dict__)

# ---------- the background encoder loader ----------
def test_loader_success_makes_the_encoder_available(monkeypatch):
    fake_module = types.SimpleNamespace(get_encoding=lambda name: FakeEncoder())
    monkeypatch.setitem(sys.modules, "tiktoken", fake_module)
    tokens._load("cl100k_base")
    assert tokens._get_encoder() is not None
    assert tokens.count_text_tokens("a b c") == 3


def test_loader_failure_falls_back_to_the_heuristic(monkeypatch, caplog):
    def fail(name):
        raise ValueError("Unknown encoding")

    monkeypatch.setitem(sys.modules, "tiktoken", types.SimpleNamespace(get_encoding=fail))
    caplog.set_level(logging.WARNING, logger="gateway.usage")
    monkeypatch.setattr(tokens.settings, "token_encoding", "cl100k_base")
    tokens._load("cl100k_base")
    assert tokens._get_encoder() is None
    assert tokens.encoder_status() == "failed"
    assert tokens.count_text_tokens("abcd") == 1  # heuristic
    assert any("unavailable" in m for m in caplog.messages)


def test_an_empty_encoding_name_disables_tiktoken():
    # the suite sets token_encoding="" (see conftest), so nothing is started
    tokens.start_encoder_loading()
    assert tokens.encoder_status() == "disabled"
    assert tokens._get_encoder() is None


def test_start_loading_does_not_block_or_restart(monkeypatch):
    calls = []
    monkeypatch.setattr(tokens.settings, "token_encoding", "cl100k_base")
    monkeypatch.setattr(tokens, "_load", lambda name: calls.append(name))
    tokens.start_encoder_loading()
    tokens.start_encoder_loading()  # already loading: no second thread
    import time

    time.sleep(0.05)  # let the background thread run
    assert calls == ["cl100k_base"]
    assert tokens.encoder_status() == "loading"

def test_cached_tokens_survive_usage_settlement():
    r = response(
        usage=Usage(
            prompt_tokens=100,
            completion_tokens=20,
            total_tokens=120,
            prompt_tokens_details={
                "cached_tokens": 60
            },
        )
    )

    result = tokens.apply_usage(
        [],
        r,
        "groq",
        "openai/gpt-oss-20b",
    )

    assert result.cached_tokens == 60

    assert (
        r.usage.model_dump()["prompt_tokens_details"]
        == {"cached_tokens": 60}
    )

    assert result.prompt_tokens == 100
    assert result.total_tokens == 120


def test_usage_without_cache_metadata_keeps_original_shape():
    reported = Usage(
        prompt_tokens=5,
        completion_tokens=2,
        total_tokens=7,
    )

    assert reported.model_dump() == {
        "prompt_tokens": 5,
        "completion_tokens": 2,
        "total_tokens": 7,
    }


def test_estimated_usage_has_no_cached_tokens():
    result = tokens.resolve_usage(
        None,
        [{"role": "user", "content": "hello"}],
        "hello",
    )

    assert result.source == "estimated"
    assert result.cached_tokens is None


@pytest.mark.parametrize(
    "cached",
    [-1, 101, True, 2.5],
)
def test_malformed_cached_token_metadata_is_rejected(cached):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Usage(
            prompt_tokens=100,
            completion_tokens=10,
            total_tokens=110,
            prompt_tokens_details={
                "cached_tokens": cached
            },
        )


def test_cached_tokens_are_logged(caplog):
    caplog.set_level(
        logging.INFO,
        logger="gateway.usage",
    )

    r = response(
        usage=Usage(
            prompt_tokens=100,
            completion_tokens=10,
            total_tokens=110,
            prompt_tokens_details={
                "cached_tokens": 40
            },
        )
    )

    tokens.apply_usage(
        [],
        r,
        "groq",
        "openai/gpt-oss-20b",
    )

    record = next(
        record
        for record in caplog.records
        if record.getMessage() == "usage"
    )

    assert record.cached_tokens == 40
