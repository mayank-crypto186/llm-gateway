from types import SimpleNamespace

import pytest

from app.providers.base import ProviderError
from app.router import build_router
from app.routing import (
    DEFAULT_RULES_PATH,
    Routed,
    RoutingConfigError,
    UnknownTierError,
    apply_route_headers,
    build_routing,
    decide,
    explain,
    extract_features,
    load_routing,
    parse_route,
    route_request,
)
from app.schemas import ChatCompletionRequest, ChatMessage

TARGETS = {"fast", "big"}
GOOD_RULE = {"name": "short", "tier": "cheap", "when": {"max_chars": 100}}


def is_target(name):
    return name in TARGETS


def req(text="hi", *, system=None, history=(), model="auto"):
    messages = []
    if system:
        messages.append(ChatMessage(role="system", content=system))
    messages.extend(history)
    messages.append(ChatMessage(role="user", content=text))
    return ChatCompletionRequest(model=model, messages=messages)


def with_rules(*rules):
    return {"default": "cheap", "tiers": {"cheap": "fast", "strong": "big"}, "rules": list(rules)}


def route_with(*rules):
    return parse_route("auto", with_rules(*rules), is_target)


# ---------- validating a route ----------
BAD_ROUTES = [
    "not a mapping",
    {"default": "cheap", "tiers": {"cheap": "fast"}, "surprise": 1},
    {"default": "cheap"},  # no tiers
    {"default": "cheap", "tiers": {}},
    {"default": "cheap", "tiers": ["cheap"]},
    {"default": "cheap", "tiers": {"Cheap": "fast"}},  # tier names are lowercase
    {"default": "cheap", "tiers": {"a b": "fast"}},
    {"default": "cheap", "tiers": {"x" * 33: "fast"}},
    {"default": "cheap", "tiers": {"cheap": "nope"}},  # not a model or group
    {"default": "cheap", "tiers": {"cheap": 5}},
    {"default": "missing", "tiers": {"cheap": "fast"}},
    {"tiers": {"cheap": "fast"}},  # no default
    {"default": ["cheap"], "tiers": {"cheap": "fast"}},
    {"default": "cheap", "tiers": {"cheap": "fast"}, "rules": "not a list"},
    with_rules(*[{**GOOD_RULE, "name": f"rule {i}"} for i in range(21)]),  # too many rules
    with_rules("not a mapping"),
    with_rules({**GOOD_RULE, "extra": 1}),
    with_rules({"tier": "cheap", "when": {"max_chars": 1}}),  # no name
    with_rules({"name": "r", "when": {"max_chars": 1}}),  # no tier
    with_rules({"name": "r", "tier": "cheap"}),  # no conditions
    with_rules({**GOOD_RULE, "name": ""}),
    with_rules({**GOOD_RULE, "name": "bad/name"}),
    with_rules({**GOOD_RULE, "name": 5}),
    with_rules({**GOOD_RULE, "name": "default"}),  # reserved: what a decision reports
    with_rules({**GOOD_RULE, "name": "override"}),
    with_rules({**GOOD_RULE, "tier": "nope"}),
    with_rules({**GOOD_RULE, "tier": ["cheap"]}),
    with_rules(GOOD_RULE, GOOD_RULE),  # duplicate names
]

BAD_WHEN = [
    {},
    "max_chars: 5",
    {"unknown": 1},
    {"max_chars": -1},
    {"max_chars": "5"},
    {"max_chars": True},
    {"max_chars": 1.5},
    {"contains_any": "word"},
    {"contains_any": []},
    {"contains_any": [""]},
    {"contains_any": [5]},
    {"contains_any": [False]},  # YAML turns an unquoted `no` into False
    {"contains_none": ["x" * 65]},
    {"contains_any": [str(i) for i in range(51)]},
    {"code_block": "yes"},
    {"non_text": 1},
    {"has_system": None},
    {"min_chars": 10, "max_chars": 5},
    {"min_messages": 3, "max_messages": 2},
]


@pytest.mark.parametrize("data", BAD_ROUTES)
def test_invalid_routes_are_rejected(data):
    with pytest.raises(RoutingConfigError):
        parse_route("auto", data, is_target)


@pytest.mark.parametrize("when", BAD_WHEN)
def test_invalid_conditions_are_rejected(when):
    with pytest.raises(RoutingConfigError):
        route_with({**GOOD_RULE, "when": when})


def test_a_valid_route_is_parsed_and_normalized():
    config = route_with(
        {
            "name": "r1",
            "tier": "cheap",
            "when": {"max_chars": 10, "contains_none": [" Code ", "code", "DEBUG"], "code_block": False},
        }
    )
    assert config.default == "cheap" and config.tiers == {"cheap": "fast", "strong": "big"}
    assert config.rules[0].conditions == {
        "max_chars": 10,
        "contains_none": ("code", "debug"),
        "code_block": False,
    }


def test_a_route_without_rules_is_valid_and_zero_is_a_valid_bound():
    assert parse_route("auto", {"default": "cheap", "tiers": {"cheap": "fast"}}, is_target).rules == ()
    assert route_with({"name": "any", "tier": "cheap", "when": {"min_chars": 0}}).rules


# ---------- reading a request ----------
def test_features_of_a_plain_prompt():
    f = extract_features(req("Hello There", system="Be brief."))
    assert f.chars == len("Be brief.") + len("Hello There")
    assert (f.messages, f.last_user) == (2, "hello there")
    assert (f.code_block, f.non_text, f.has_system) == (False, False, True)


def test_features_count_the_whole_conversation_but_look_at_the_last_user_message():
    history = [
        ChatMessage(role="user", content="first"),
        ChatMessage(role="assistant", content="second"),
    ]
    f = extract_features(req("THIRD", history=history))
    assert (f.chars, f.messages, f.last_user) == (len("first") + len("second") + len("THIRD"), 3, "third")
    trailing = ChatCompletionRequest(
        model="auto",
        messages=[ChatMessage(role="user", content="Question"), ChatMessage(role="assistant", content="Answer")],
    )
    assert extract_features(trailing).last_user == "question"
    only_system = ChatCompletionRequest(model="auto", messages=[ChatMessage(role="system", content="x")])
    assert extract_features(only_system).last_user == ""


def test_text_parts_are_joined_and_other_parts_are_flagged():
    message = ChatMessage(
        role="user",
        content=[
            {"type": "text", "text": "a"},
            {"type": "text", "text": "b"},
            {"type": "image_url", "image_url": {"url": "https://example.com/x.png"}},
        ],
    )
    f = extract_features(ChatCompletionRequest(model="auto", messages=[message]))
    assert (f.chars, f.last_user, f.non_text) == (3, "a\nb", True)
    empty = ChatCompletionRequest(model="auto", messages=[ChatMessage(role="user", content=None)])
    assert extract_features(empty).chars == 0


def test_code_fences_are_detected_anywhere():
    assert extract_features(req("Fix this:\n```\nprint(1)\n```")).code_block is True
    assert extract_features(req("no fence")).code_block is False


# ---------- deciding ----------
def test_the_first_matching_rule_wins():
    config = route_with(
        {"name": "has-code", "tier": "strong", "when": {"contains_any": ["code"]}},
        {"name": "short", "tier": "cheap", "when": {"max_chars": 100}},
    )
    assert decide(config, req("please write code")).rule == "has-code"
    assert decide(config, req("hello")).rule == "short"


def test_a_request_that_matches_no_rule_gets_the_default_tier():
    config = route_with({"name": "tiny", "tier": "strong", "when": {"max_chars": 3}})
    decision = decide(config, req("a long enough prompt"))
    assert (decision.tier, decision.rule, decision.target) == ("cheap", "default", "fast")


def test_every_condition_of_a_rule_must_hold():
    config = route_with(
        {"name": "simple", "tier": "strong", "when": {"max_chars": 100, "contains_none": ["code"]}}
    )
    assert decide(config, req("hello")).rule == "simple"
    assert decide(config, req("hello code")).rule == "default"  # short, but it mentions code
    assert decide(config, req("x" * 101)).rule == "default"  # no code, but too long


@pytest.mark.parametrize("chars, rule", [(9, "r"), (10, "r"), (11, "default")])
def test_the_size_bounds_are_inclusive(chars, rule):
    config = route_with({"name": "r", "tier": "strong", "when": {"max_chars": 10}})
    assert decide(config, req("x" * chars)).rule == rule
    config = route_with({"name": "r", "tier": "strong", "when": {"min_chars": 10}})
    assert decide(config, req("x" * chars)).rule == ("r" if chars >= 10 else "default")


def test_message_counts():
    config = route_with({"name": "short-chat", "tier": "strong", "when": {"max_messages": 2}})
    assert decide(config, req("hi", system="s")).rule == "short-chat"
    history = [ChatMessage(role="user", content="a"), ChatMessage(role="assistant", content="b")]
    assert decide(config, req("hi", history=history)).rule == "default"


def test_keywords_ignore_case_and_match_as_substrings():
    config = route_with({"name": "hard", "tier": "strong", "when": {"contains_any": ["analy"]}})
    for text in ("Please ANALYSE this", "an Analysis of it", "analyze", "unanalysed"):
        assert decide(config, req(text)).rule == "hard"
    assert decide(config, req("hello")).rule == "default"


def test_keywords_only_look_at_the_last_user_message():
    config = route_with({"name": "plain", "tier": "strong", "when": {"contains_none": ["code"]}})
    history = [ChatMessage(role="user", content="write code"), ChatMessage(role="assistant", content="ok")]
    assert decide(config, req("thanks", history=history, system="You write code.")).rule == "plain"


def test_flag_conditions():
    config = route_with(
        {"name": "fenced", "tier": "strong", "when": {"code_block": True}},
        {"name": "system", "tier": "strong", "when": {"has_system": True}},
        {"name": "images", "tier": "strong", "when": {"non_text": True}},
    )
    assert decide(config, req("```x```")).rule == "fenced"
    assert decide(config, req("hi", system="s")).rule == "system"
    image = ChatMessage(role="user", content=[{"type": "image_url", "image_url": {"url": "x"}}])
    assert decide(config, ChatCompletionRequest(model="auto", messages=[image])).rule == "images"
    assert decide(config, req("hi")).rule == "default"


def test_an_override_beats_the_rules_and_must_name_a_tier():
    config = route_with({"name": "short", "tier": "cheap", "when": {"max_chars": 100}})
    decision = decide(config, req("hello"), override="strong")
    assert (decision.tier, decision.rule, decision.target, decision.features) == ("strong", "override", "big", None)
    with pytest.raises(UnknownTierError) as exc:
        decide(config, req("hello"), override="nonsense")
    assert exc.value.tiers == ("cheap", "strong")


def test_disabled_routing_always_uses_the_default_tier_and_ignores_overrides():
    config = route_with({"name": "short", "tier": "strong", "when": {"max_chars": 100}})
    decision = decide(config, req("hello"), override="strong", enabled=False)
    assert (decision.tier, decision.rule) == ("cheap", "disabled")


def test_explain_lists_the_failed_conditions_of_every_rule():
    config = route_with(
        {"name": "simple", "tier": "cheap", "when": {"max_chars": 5, "contains_none": ["code"]}},
        {"name": "any-length", "tier": "strong", "when": {"min_chars": 0}},
    )
    assert explain(config, req("write code")) == [
        {"rule": "simple", "tier": "cheap", "failed": ["max_chars", "contains_none"]},
        {"rule": "any-length", "tier": "strong", "failed": []},
    ]


# ---------- the routing table ----------
KNOWN = {"groq", "gemini"}
MODELS = {
    "models": {"gemini-a": "gemini", "llama-a": "groq"},
    "groups": {
        "chain": [
            {"provider": "gemini", "model": "gemini-a"},
            {"provider": "groq", "model": "llama-a"},
        ]
    },
}
RULES = {
    "routes": {
        "auto": {
            "default": "strong",
            "tiers": {"cheap": "llama-a", "strong": "chain"},
            "rules": [{"name": "short", "tier": "cheap", "when": {"max_chars": 20}}],
        }
    }
}


@pytest.fixture
def router():
    return build_router(MODELS, KNOWN)


@pytest.fixture
def table(router):
    return build_routing(RULES, router)


def names(routed):
    return [(t.provider, t.model) for t in routed.targets]


def test_a_short_prompt_gets_the_cheap_tier(table, router):
    routed = table.route(router, req("hi"))
    assert (routed.tier, routed.rule, routed.cache_model) == ("cheap", "short", "auto#cheap")
    assert names(routed) == [("groq", "llama-a")]


def test_a_longer_prompt_gets_the_strong_tier_with_its_fallbacks(table, router):
    routed = table.route(router, req("a prompt that is clearly longer than twenty characters"))
    assert (routed.tier, routed.rule, routed.cache_model) == ("strong", "default", "auto#strong")
    assert names(routed) == [("gemini", "gemini-a"), ("groq", "llama-a")]


def test_a_model_that_is_not_routed_resolves_as_before(table, router):
    routed = table.route(router, req("hi", model="chain"), override="cheap")  # the override is ignored
    assert (routed.tier, routed.rule, routed.cache_model) == (None, None, "chain")
    assert names(routed) == names(Routed(router.resolve("chain")))


def test_an_unknown_model_is_still_a_404(table, router):
    with pytest.raises(ProviderError) as exc:
        table.route(router, req("hi", model="nope"))
    assert exc.value.code == "model_not_found"


def test_the_override_is_normalized_validated_and_never_echoed(table, router):
    routed = table.route(router, req("hello world, a longer prompt than twenty"), override=" CHEAP ")
    assert (routed.tier, routed.rule) == ("cheap", "override")
    blank = table.route(router, req("hi"), override="   ")
    assert blank.rule == "short"  # a blank override is no override
    with pytest.raises(ProviderError) as exc:
        table.route(router, req("hi"), override="nonsense-tier")
    assert exc.value.code == "invalid_route_override"
    message = exc.value.to_dict()["error"]["message"]
    assert "cheap" in message and "strong" in message and "nonsense" not in message


def test_disabled_routing_uses_the_default_tier(table, router):
    routed = table.route(router, req("hi"), override="cheap", enabled=False)
    assert (routed.tier, routed.rule) == ("strong", "disabled")


def test_route_request_without_a_table_just_resolves(router):
    state = SimpleNamespace(router=router)
    routed = route_request(state, req("hi", model="chain"))
    assert routed.tier is None and routed.cache_model == "chain"
    with pytest.raises(ProviderError):
        route_request(state, req("hi", model="auto"))  # no routing table: "auto" is unknown


def test_route_request_with_a_table_routes(router, table):
    routed = route_request(SimpleNamespace(router=router, routing=table), req("hi"))
    assert routed.tier == "cheap"


def test_route_headers_only_for_routed_models():
    class Response:
        headers = {}

    routed_response, plain_response = Response(), Response()
    routed_response.headers, plain_response.headers = {}, {}
    apply_route_headers(routed_response, Routed([], "cheap", "short", "auto#cheap"))
    apply_route_headers(plain_response, Routed([], cache_model="chain"))
    assert routed_response.headers == {"X-Gateway-Route-Tier": "cheap", "X-Gateway-Route-Rule": "short"}
    assert plain_response.headers == {}


# ---------- validating the routing file against the models ----------
GOOD_ROUTE = {"default": "cheap", "tiers": {"cheap": "llama-a"}}


@pytest.mark.parametrize(
    "data",
    [
        "not a mapping",
        {"routes": "not a mapping"},
        {"routes": {"auto": GOOD_ROUTE}, "extra": 1},
        {"routes": {"gemini-a": GOOD_ROUTE}},  # the name of a model
        {"routes": {"chain": GOOD_ROUTE}},  # the name of a group
        {"routes": {"auto": {"default": "cheap", "tiers": {"cheap": "unknown-model"}}}},
        {"routes": {"auto": GOOD_ROUTE, "other": {"default": "x", "tiers": {"x": "auto"}}}},  # a tier cannot be a route
    ],
)
def test_invalid_routing_files_are_rejected(router, data):
    with pytest.raises(RoutingConfigError):
        build_routing(data, router)


@pytest.mark.parametrize("data", [None, {}, {"routes": None}, {"routes": {}}])
def test_no_routes_is_valid(router, data):
    assert build_routing(data, router).names() == []


def test_loading_from_a_file(tmp_path, router):
    path = tmp_path / "rules.yaml"
    path.write_text(
        "routes:\n  auto:\n    default: strong\n    tiers:\n      cheap: llama-a\n      strong: chain\n"
        "    rules:\n      - name: tiny\n        tier: cheap\n        when:\n          max_chars: 10\n"
        "          contains_none: [no, yes]\n",
        encoding="utf-8",
    )
    with pytest.raises(RoutingConfigError):  # YAML turns an unquoted no/yes into booleans
        load_routing(router, path)
    path.write_text(path.read_text(encoding="utf-8").replace("[no, yes]", "['no', 'yes']"), encoding="utf-8")
    assert load_routing(router, path).names() == ["auto"]


def test_unreadable_and_invalid_files_are_reported_with_their_path(tmp_path, router):
    with pytest.raises(RoutingConfigError) as missing:
        load_routing(router, tmp_path / "nope.yaml")
    assert "nope.yaml" in str(missing.value)
    bad = tmp_path / "bad.yaml"
    bad.write_text("routes: [unclosed", encoding="utf-8")
    with pytest.raises(RoutingConfigError):
        load_routing(router, bad)
    wrong = tmp_path / "wrong.yaml"
    wrong.write_text("routes:\n  auto: nope\n", encoding="utf-8")
    with pytest.raises(RoutingConfigError) as invalid:
        load_routing(router, wrong)
    assert "wrong.yaml" in str(invalid.value)


# ---------- the rules that ship with the gateway ----------
@pytest.fixture
def shipped(monkeypatch):
    from app.config import settings
    from app.router import load_router

    monkeypatch.setattr(settings, "model_routes_path", "")
    monkeypatch.setattr(settings, "routing_rules_path", "")
    router = load_router(KNOWN)
    return router, load_routing(router)


def test_the_shipped_rules_file_exists_and_is_valid(shipped):
    assert DEFAULT_RULES_PATH.exists()
    assert "auto" in shipped[1].names()


@pytest.mark.parametrize(
    "text, tier",
    [
        ("What is the capital of France?", "cheap"),
        ("Translate 'good morning' into Spanish.", "cheap"),
        ("Write a function that parses a CSV file", "strong"),
        ("Please analyse this contract", "strong"),
        ("Explain step by step how TCP works", "strong"),
        ("Fix this:\n```\nprint(1)\n```", "strong"),
        ("Design a distributed cache", "strong"),
        ("Find the integral of x squared", "strong"),
        ("Give a rigorous proof", "strong"),
        ("Plan a PostgreSQL migration", "strong"),
        ("Troubleshoot Redis connection failures", "strong"),
        ("Optimize a SQL query", "strong"),
        ("Review this contract", "strong"),
        ("Describe security controls", "strong"),
        ("Develop a fault-tolerant architecture", "strong"),
        ("x " * 400, "strong"),  # longer than 600 characters
    ],
)
def test_the_shipped_rules_route_typical_prompts(shipped, text, tier):
    router, table = shipped
    assert table.route(router, req(text)).tier == tier


def test_a_long_conversation_goes_to_the_strong_tier(shipped):
    router, table = shipped
    history = [
        ChatMessage(role="user", content="a"),
        ChatMessage(role="assistant", content="b"),
        ChatMessage(role="user", content="c"),
        ChatMessage(role="assistant", content="d"),
    ]
    assert table.route(router, req("and then?", history=history)).tier == "strong"  # five messages
    assert table.route(router, req("and then?", history=history[:2])).tier == "cheap"

@pytest.mark.parametrize("name", ["", "auto#cheap", 123, "auto\nroute"])
def test_invalid_routed_names(router, name):
    with pytest.raises(RoutingConfigError):
        build_routing({"routes": {name: GOOD_ROUTE}}, router)


def test_cache_alias_cannot_collide_with_direct_model():
    config = {**MODELS, "models": {**MODELS["models"], "auto#cheap": "groq"}}
    router = build_router(config, KNOWN)
    with pytest.raises(RoutingConfigError, match="cache identity"):
        build_routing(RULES, router)


def test_duplicate_yaml_condition_rejected_with_path(tmp_path, router):
    path = tmp_path / "duplicate.yaml"
    path.write_text(
        "routes:\n  auto:\n    default: cheap\n    tiers: {cheap: llama-a}\n"
        "    rules:\n      - name: short\n        tier: cheap\n"
        "        when: {max_chars: 1, max_chars: 999999}\n",
        encoding="utf-8",
    )
    with pytest.raises(RoutingConfigError, match="duplicate.yaml.*not valid YAML"):
        load_routing(router, path)


def test_non_string_tier_name_not_coerced():
    with pytest.raises(RoutingConfigError):
        parse_route("auto", {"default": "1", "tiers": {1: "fast"}}, is_target)


def test_min_messages_is_inclusive():
    config = route_with({"name": "history", "tier": "strong", "when": {"min_messages": 2}})
    assert decide(config, req("hi")).rule == "default"
    assert decide(config, req("hi", system="brief")).rule == "history"
