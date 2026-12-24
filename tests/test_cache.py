import logging
import time
import json
from decimal import Decimal
from types import SimpleNamespace

import pytest
from starlette.responses import Response

from app import cache as cache_module
from app.cache import (
    KEY_PREFIX,
    CachedEntry,
    ExactCache,
    cache_key,
    decode_entry,
    encode_entry,
    ineligible_reason,
    serve_cache_hit,
    storable,
    CacheLookup,
    apply_cache_headers,
    store_after_miss,
)
from app.cache_rules import CacheRules

from app.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Choice,
    ResponseMessage,
    Usage,
)
from app.usage_log import UsageContext
from tests.helpers.fake_redis import FakeRedis


def req(content="hi", **kwargs) -> ChatCompletionRequest:
    kwargs.setdefault("model", "m")
    return ChatCompletionRequest(
        messages=[ChatMessage(role="user", content=content)], **kwargs
    )


def key_of(request, scope="key:a") -> str:
    return cache_key(request, scope)


def resp(content="Hello!", finish="stop", usage=None) -> ChatCompletionResponse:
    return ChatCompletionResponse(
        id="chatcmpl-original",
        created=1,
        model="gem-x",
        choices=[Choice(message=ResponseMessage(content=content), finish_reason=finish)],
        usage=usage or Usage(prompt_tokens=5, completion_tokens=2, total_tokens=7),
    )


class Clock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def make_cache(redis=None, clock=None, **kwargs):
    kwargs.setdefault("ttl", 60)
    kwargs.setdefault("max_ttl", 86_400)
    kwargs.setdefault("max_entry_bytes", 100_000)
    kwargs.setdefault("timeout", 0.2)
    kwargs.setdefault("scope", "key")
    kwargs.setdefault("max_temperature", 0.0)
    kwargs.setdefault("allow_opt_in", True)
    kwargs.setdefault("cooldown", 10.0)
    return ExactCache(redis or FakeRedis(), clock=clock or Clock(), **kwargs)


# ---------- the key ----------
def test_the_key_is_a_sha256_hex_digest():
    key = key_of(req(temperature=0.0))
    assert len(key) == 64 and set(key) <= set("0123456789abcdef")


def test_the_same_request_gives_the_same_key():
    assert key_of(req("héllo 日本", temperature=0.0)) == key_of(req("héllo 日本", temperature=0.0))


@pytest.mark.parametrize(
    "other",
    [
        req("hi!", temperature=0.0),
        req(" hi", temperature=0.0),  # exact: whitespace counts
        req("Hi", temperature=0.0),  # exact: case counts
        req("hi", model="other", temperature=0.0),
        req("hi", temperature=0.1),
        req("hi", temperature=0.0, top_p=0.5),
        req("hi", temperature=0.0, max_tokens=10),
        req("hi", temperature=0.0, stop="x"),
        req([{"type": "text", "text": "hi"}], temperature=0.0),  # a different content shape
    ],
)
def test_anything_that_can_change_the_answer_changes_the_key(other):
    assert key_of(req("hi", temperature=0.0)) != key_of(other)


def test_things_that_cannot_change_the_answer_do_not_change_the_key():
    base = key_of(req("hi", temperature=0.0))
    assert key_of(req("hi", temperature=0, user="alice")) == base
    assert key_of(req("hi", temperature=0.0, stream=True)) == base
    assert key_of(req("hi", temperature=0.0, stop=[])) == base
    assert key_of(req("a", temperature=0.0, stop="x")) == key_of(req("a", temperature=0.0, stop=["x"]))
    assert key_of(req("a", temperature=0.0, stop=["x", "y"])) == key_of(
        req("a", temperature=0.0, stop=["y", "x"])
    )


def test_message_order_roles_and_names_matter():
    def request(messages):
        return ChatCompletionRequest(model="m", messages=messages, temperature=0.0)

    a = ChatMessage(role="system", content="be brief")
    b = ChatMessage(role="user", content="hi")
    assert key_of(request([a, b])) != key_of(request([b, a]))
    assert key_of(request([b])) != key_of(
        request([ChatMessage(role="assistant", content="hi")])
    )
    assert key_of(request([b])) != key_of(
        request([ChatMessage(role="user", content="hi", name="bob")])
    )


def test_the_scope_separates_keys_unless_it_is_global():
    request = req("hi", temperature=0.0)
    assert key_of(request, "key:a") != key_of(request, "key:b")
    assert key_of(request, "global") == key_of(request, "global")


def test_bumping_the_key_version_invalidates_everything(monkeypatch):
    request = req("hi", temperature=0.0)
    before = key_of(request)
    monkeypatch.setattr(cache_module, "KEY_VERSION", cache_module.KEY_VERSION + 1)
    assert key_of(request) != before


# ---------- what may be cached ----------
@pytest.mark.parametrize(
    "request_, reason",
    [
        (req("hi", temperature=0.0, stream=True), "streaming"),
        (req("hi"), "no_temperature"),
        (req("hi", temperature=0.7), "temperature"),
        (req("hi", temperature=0.0, n=2), "n"),
        (req("hi", temperature=0.0), None),
    ],
)
def test_eligibility(request_, reason):
    assert ineligible_reason(request_, 0.0) == reason


def test_a_higher_temperature_limit_admits_more():
    assert ineligible_reason(req("hi", temperature=0.3), 0.5) is None
    assert ineligible_reason(req("hi", temperature=0.6), 0.5) == "temperature"


@pytest.mark.parametrize(
    "response, expected",
    [
        (resp(), True),
        (resp(finish="length"), False),
        (resp(finish="content_filter"), False),
        (resp(content=""), False),
        (resp(content="   \n"), False),
        (resp(content=None), False),
    ],
)
def test_only_complete_answers_are_storable(response, expected):
    assert storable(response) is expected


def test_a_response_without_choices_is_not_storable():
    empty = resp()
    empty.choices = []
    assert storable(empty) is False


# ---------- the stored entry ----------
def test_an_entry_round_trips():
    raw = encode_entry(resp("Ünïcode ✓"), "gemini", "gem-x", "provider", stored_at=900.0)
    entry = decode_entry(raw, "k" * 64, now=907.5)
    assert entry.response.choices[0].message.content == "Ünïcode ✓"
    assert entry.response.usage.total_tokens == 7
    assert (entry.provider, entry.model, entry.usage_source) == ("gemini", "gem-x", "provider")
    assert entry.age_seconds == 7
    assert decode_entry(raw.decode("utf-8"), "k", 907.5) is not None  # str as well as bytes


@pytest.mark.parametrize(
    "raw",
    [
        b"not json",
        b"[]",
        b'{"v": 99}',
        b'{"v": 1}',
        b'{"v": 1, "stored_at": 1, "provider": "p", "model": "m", "usage_source": "provider", "response": {"id": 1}}',
        b"",
    ],
)
def test_unreadable_entries_read_as_a_miss(raw):
    assert decode_entry(raw, "k", 1000.0) is None


# ---------- the cache ----------
@pytest.mark.asyncio
async def test_miss_store_then_hit():
    redis, clock = FakeRedis(), Clock()
    cache = make_cache(redis, clock)
    request = req("hi", temperature=0.0)

    first = await cache.lookup(request, "k1")
    assert (first.status, first.entry) == ("MISS", None) and first.key
    assert await cache.store(first.key, resp(), "gemini", "gem-x", "provider") is True
    assert redis.ttls[KEY_PREFIX + first.key] == 60

    clock.advance(7)
    second = await cache.lookup(request, "k1")
    assert second.status == "HIT" and second.key == first.key
    assert second.entry.age_seconds == 7
    assert second.entry.response.choices[0].message.content == "Hello!"
    assert (second.entry.provider, second.entry.model) == ("gemini", "gem-x")
    assert cache.stats()["hits"] == 1 and cache.stats()["misses"] == 1


@pytest.mark.asyncio
async def test_entries_are_private_to_a_key_unless_the_scope_is_global():
    request = req("hi", temperature=0.0)
    private, shared = make_cache(scope="key"), make_cache(scope="global")
    for cache in (private, shared):
        first = await cache.lookup(request, "k1")
        await cache.store(first.key, resp(), "gemini", "gem-x", "provider")
    assert (await private.lookup(request, "k2")).status == "MISS"
    assert (await private.lookup(request, "k1")).status == "HIT"
    assert (await shared.lookup(request, "k2")).status == "HIT"


@pytest.mark.asyncio
async def test_ineligible_requests_never_touch_redis():
    redis = FakeRedis()
    cache = make_cache(redis)
    for request in (req("hi"), req("hi", temperature=0.9), req("hi", temperature=0.0, stream=True)):
        lookup = await cache.lookup(request, "k1")
        assert (lookup.status, lookup.key) == ("BYPASS", None)
    assert redis.calls == []
    assert cache.stats()["bypasses"] == 3


@pytest.mark.asyncio
async def test_incomplete_and_oversized_answers_are_not_stored():
    redis = FakeRedis()
    cache = make_cache(redis, max_entry_bytes=200)
    lookup = await cache.lookup(req("hi", temperature=0.0), "k1")
    assert await cache.store(lookup.key, resp(finish="length"), "p", "m", "provider") is False
    assert await cache.store(lookup.key, resp("x" * 500), "p", "m", "provider") is False
    assert [call for call in redis.calls if call[0] == "set"] == []
    assert cache.stats()["skipped"] == 2


@pytest.mark.asyncio
async def test_neither_the_key_nor_the_value_contains_the_prompt():
    redis = FakeRedis()
    cache = make_cache(redis)
    lookup = await cache.lookup(req("my secret prompt", temperature=0.0), "k1")
    await cache.store(lookup.key, resp("an answer"), "p", "m", "provider")
    for name, value in redis.data.items():
        assert "secret" not in name and b"secret" not in value


@pytest.mark.asyncio
async def test_a_redis_error_bypasses_the_cache_and_backs_off():
    redis, clock = FakeRedis(), Clock()
    cache = make_cache(redis, clock, cooldown=10.0)
    request = req("hi", temperature=0.0)
    redis.error = ConnectionError("down")

    assert (await cache.lookup(request, "k1")).status == "BYPASS"
    calls = len(redis.calls)
    assert (await cache.lookup(request, "k1")).status == "BYPASS"
    assert len(redis.calls) == calls  # during the cooldown Redis is not even tried

    redis.error = None
    clock.advance(11)
    assert (await cache.lookup(request, "k1")).status == "MISS"  # tried again, and it works
    assert cache.stats()["errors"] == 1


@pytest.mark.asyncio
async def test_a_slow_redis_is_not_waited_for():
    redis = FakeRedis()
    redis.delay = 0.5
    cache = make_cache(redis, timeout=0.05)
    started = time.monotonic()
    lookup = await cache.lookup(req("hi", temperature=0.0), "k1")
    assert lookup.status == "BYPASS"
    assert time.monotonic() - started < 0.4


@pytest.mark.asyncio
async def test_a_failing_store_is_silent():
    redis, clock = FakeRedis(), Clock()
    cache = make_cache(redis, clock)
    lookup = await cache.lookup(req("hi", temperature=0.0), "k1")
    redis.error = RuntimeError("boom")
    assert await cache.store(lookup.key, resp(), "p", "m", "provider") is False
    assert (await cache.lookup(req("hi", temperature=0.0), "k1")).status == "BYPASS"


@pytest.mark.asyncio
async def test_repeated_failures_log_one_warning(caplog):
    caplog.set_level(logging.WARNING, logger="gateway.cache")
    redis, clock = FakeRedis(), Clock()
    redis.error = ConnectionError("down")
    cache = make_cache(redis, clock, cooldown=10.0)
    request = req("hi", temperature=0.0)

    await cache.lookup(request, "k1")
    clock.advance(11)
    await cache.lookup(request, "k1")  # a second failure, still within 30 s
    assert len([m for m in caplog.messages if "cache_unavailable" in m]) == 1
    clock.advance(31)
    await cache.lookup(request, "k1")
    assert len([m for m in caplog.messages if "cache_unavailable" in m]) == 2


@pytest.mark.asyncio
async def test_an_unreadable_entry_is_a_miss_that_gets_replaced(caplog):
    caplog.set_level(logging.WARNING, logger="gateway.cache")
    redis = FakeRedis()
    cache = make_cache(redis)
    request = req("hi", temperature=0.0)
    first = await cache.lookup(request, "k1")
    redis.data[KEY_PREFIX + first.key] = b"garbage"

    second = await cache.lookup(request, "k1")
    assert (second.status, second.key) == ("MISS", first.key)
    assert any("cache_entry_unreadable" in m for m in caplog.messages)
    await cache.store(second.key, resp(), "p", "m", "provider")
    assert (await cache.lookup(request, "k1")).status == "HIT"


# ---------- serving a hit ----------
class RecordingLogger:
    def __init__(self):
        self.records = []

    def log(self, record):
        self.records.append(record)
        return True


def test_a_hit_is_a_fresh_response_with_cost_headers_and_a_zero_cost_usage_record():
    recorder = RecordingLogger()
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(usage_logger=recorder))
    )
    ctx = UsageContext(key_id="k", requested_model="chain", started=time.monotonic(), request_id="r1")
    original = resp("Hello!")
    entry = CachedEntry(
        key="a" * 64,
        response=original,
        provider="gemini",
        model="gem-x",
        usage_source="provider",
        age_seconds=12,
    )
    response = Response()

    hit = serve_cache_hit(request, response, ctx, entry)

    assert hit.id.startswith("chatcmpl-") and hit.id != "chatcmpl-original"
    assert hit.created != original.created
    assert hit.choices == original.choices and hit.usage == original.usage
    assert original.id == "chatcmpl-original"  # the stored object is untouched
    headers = response.headers
    assert headers["x-gateway-provider"] == "gemini"
    assert headers["x-gateway-model"] == "gem-x"
    assert headers["x-gateway-fallbacks"] == "0"
    assert headers["x-gateway-usage-source"] == "provider"
    assert headers["x-gateway-cost-usd"] == "0.0000000000"
    assert headers["age"] == "12"

    (record,) = recorder.records
    assert record.cache_hit is True
    assert record.cost_usd == Decimal(0)
    assert (record.status, record.provider, record.model) == ("ok", "gemini", "gem-x")
    assert (record.prompt_tokens, record.completion_tokens, record.total_tokens) == (5, 2, 7)
    assert (record.usage_source, record.requested_model, record.fallbacks) == ("provider", "chain", 0)
    assert ctx.logged is True

# ---------- cache rules ----------
async def seed(cache, request, key_id="k1", response=None):
    """Put an answer in the cache for a cacheable request, and return its key."""
    lookup = await cache.lookup(request, key_id)
    assert lookup.key
    await cache.store(lookup.key, response or resp(), "gemini", "gem-x", "provider")
    return lookup.key


@pytest.mark.asyncio
async def test_opt_in_caches_a_request_without_a_temperature():
    cache = make_cache()
    request = req("hi")  # no temperature
    plain = await cache.lookup(request, "k1")
    assert (plain.status, plain.reason) == ("BYPASS", "no_temperature")

    rules = CacheRules(opt_in=True)
    first = await cache.lookup(request, "k1", rules)
    assert (first.status, first.reason) == ("MISS", None) and first.key
    await cache.store(first.key, resp(), "p", "m", "provider")
    assert (await cache.lookup(request, "k1", rules)).status == "HIT"
    assert (await cache.lookup(request, "k1")).status == "BYPASS"  # without opting in: never read


@pytest.mark.asyncio
async def test_opt_in_allows_a_hot_request_keyed_by_its_exact_temperature():
    cache = make_cache()
    rules = CacheRules(opt_in=True)
    hot = req("hi", temperature=0.9)
    first = await cache.lookup(hot, "k1", rules)
    await cache.store(first.key, resp(), "p", "m", "provider")
    assert (await cache.lookup(hot, "k1", rules)).status == "HIT"
    assert (await cache.lookup(req("hi", temperature=0.8), "k1", rules)).status == "MISS"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_, reason",
    [
        (req("hi", temperature=0.0, stream=True), "streaming"),
        (req("hi", temperature=0.0, n=2), "n"),
    ],
)
async def test_opt_in_never_allows_streaming_or_several_choices(request_, reason):
    lookup = await make_cache().lookup(request_, "k1", CacheRules(opt_in=True))
    assert (lookup.status, lookup.reason) == ("BYPASS", reason)


@pytest.mark.asyncio
async def test_opt_in_can_be_switched_off():
    cache = make_cache(allow_opt_in=False)
    lookup = await cache.lookup(req("hi"), "k1", CacheRules(opt_in=True))
    assert (lookup.status, lookup.reason) == ("BYPASS", "opt_in_disabled")
    cacheable_anyway = await cache.lookup(req("hi", temperature=0.0), "k1", CacheRules(opt_in=True))
    assert cacheable_anyway.status == "MISS"


@pytest.mark.asyncio
async def test_no_store_neither_reads_nor_writes():
    redis = FakeRedis()
    cache = make_cache(redis)
    request = req("hi", temperature=0.0)
    await seed(cache, request)
    calls_before = len(redis.calls)
    lookup = await cache.lookup(request, "k1", CacheRules(no_store=True))
    assert (lookup.status, lookup.reason, lookup.key) == ("BYPASS", "no_store", None)
    assert len(redis.calls) == calls_before
    # no key means the endpoint has nothing to store afterwards
    response = Response()
    assert await store_after_miss(cache, lookup, None, response, resp(), "p", "m", "provider") is False


@pytest.mark.asyncio
async def test_no_cache_skips_the_read_but_refreshes_the_entry():
    redis, clock = FakeRedis(), Clock()
    cache = make_cache(redis, clock)
    request = req("hi", temperature=0.0)
    key = await seed(cache, request, response=resp("old answer"))
    clock.advance(30)
    gets_before = sum(1 for call in redis.calls if call[0] == "get")

    refresh = await cache.lookup(request, "k1", CacheRules(no_cache=True))
    assert (refresh.status, refresh.key, refresh.entry) == ("REFRESH", key, None)
    assert sum(1 for call in redis.calls if call[0] == "get") == gets_before  # nothing was read

    await cache.store(refresh.key, resp("new answer"), "p", "m", "provider")
    hit = await cache.lookup(request, "k1")
    assert hit.status == "HIT" and hit.entry.age_seconds == 0
    assert hit.entry.response.choices[0].message.content == "new answer"
    assert cache.stats()["refreshes"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "max_age, status",
    [(None, "HIT"), (100, "HIT"), (8, "HIT"), (7, "MISS"), (1, "MISS"), (0, "MISS")],
)
async def test_max_age_only_accepts_entries_that_are_young_enough(max_age, status):
    clock = Clock()
    cache = make_cache(FakeRedis(), clock)
    request = req("hi", temperature=0.0)
    key = await seed(cache, request)
    clock.advance(7)  # the entry is 7 seconds old: it is accepted only if 7 < max-age
    lookup = await cache.lookup(request, "k1", CacheRules(max_age=max_age))
    assert lookup.status == status
    assert lookup.key == key  # a stale entry still tells the endpoint where to store the fresh answer
    assert (lookup.entry is not None) == (status == "HIT")


@pytest.mark.asyncio
async def test_a_stale_entry_is_replaced_by_the_fresh_answer():
    clock = Clock()
    cache = make_cache(FakeRedis(), clock)
    request = req("hi", temperature=0.0)
    await seed(cache, request, response=resp("old"))
    clock.advance(50)
    stale = await cache.lookup(request, "k1", CacheRules(max_age=10))
    assert stale.status == "MISS"
    await cache.store(stale.key, resp("fresh"), "p", "m", "provider")
    hit = await cache.lookup(request, "k1", CacheRules(max_age=10))
    assert hit.status == "HIT" and hit.entry.response.choices[0].message.content == "fresh"
    assert cache.stats()["stale"] == 1


def test_effective_ttl_follows_the_rules_and_is_clamped():
    cache = make_cache(ttl=60, max_ttl=3600)
    assert cache.effective_ttl() == 60
    assert cache.effective_ttl(CacheRules()) == 60
    assert cache.effective_ttl(CacheRules(ttl=120)) == 120
    assert cache.effective_ttl(CacheRules(ttl=1)) == 1
    assert cache.effective_ttl(CacheRules(ttl=999_999)) == 3600


def test_the_default_ttl_cannot_exceed_the_maximum(caplog):
    caplog.set_level(logging.WARNING, logger="gateway.cache")
    assert make_cache(ttl=5000, max_ttl=3600).ttl == 3600
    assert any("CACHE_MAX_TTL_SECONDS" in m for m in caplog.messages)


@pytest.mark.asyncio
async def test_a_per_request_ttl_sets_the_redis_expiry_and_is_remembered():
    redis, clock = FakeRedis(), Clock()
    cache = make_cache(redis, clock, ttl=60, max_ttl=3600)
    request = req("hi", temperature=0.0)
    lookup = await cache.lookup(request, "k1")
    assert await cache.store(lookup.key, resp(), "p", "m", "provider", ttl=300) is True
    assert redis.ttls[KEY_PREFIX + lookup.key] == 300
    clock.advance(100)
    hit = await cache.lookup(request, "k1")
    assert (hit.entry.ttl, hit.entry.age_seconds) == (300, 100)


@pytest.mark.asyncio
async def test_a_per_request_ttl_above_the_maximum_is_clamped_when_stored():
    redis = FakeRedis()
    cache = make_cache(redis, max_ttl=3600)
    lookup = await cache.lookup(req("hi", temperature=0.0), "k1")
    await cache.store(lookup.key, resp(), "p", "m", "provider", ttl=10**6)
    assert redis.ttls[KEY_PREFIX + lookup.key] == 3600


def test_an_entry_remembers_its_ttl_and_ignores_a_bad_one():
    raw = encode_entry(resp(), "p", "m", "provider", stored_at=900.0, ttl=300)
    assert decode_entry(raw, "k", 910.0).ttl == 300
    old = encode_entry(resp(), "p", "m", "provider", stored_at=900.0)  # written without a ttl
    assert decode_entry(old, "k", 910.0).ttl is None
    for bad in ("abc", 0, -5, True, 1.5):
        tampered = json.loads(raw)
        tampered["ttl"] = bad
        entry = decode_entry(json.dumps(tampered).encode(), "k", 910.0)
        assert entry is not None and entry.ttl is None


@pytest.mark.asyncio
async def test_bypass_reasons():
    cache = make_cache()
    assert (await cache.lookup(req("hi"), "k")).reason == "no_temperature"
    assert (await cache.lookup(req("hi", temperature=0.5), "k")).reason == "temperature"
    assert (await cache.lookup(req("hi", temperature=0.0, n=2), "k")).reason == "n"
    assert (await cache.lookup(req("hi", temperature=0.0, stream=True), "k")).reason == "streaming"


@pytest.mark.asyncio
async def test_the_unavailable_reason_during_a_redis_failure_and_its_cooldown():
    redis = FakeRedis()
    redis.error = ConnectionError("down")
    cache = make_cache(redis)
    request = req("hi", temperature=0.0)
    assert (await cache.lookup(request, "k")).reason == "unavailable"
    assert (await cache.lookup(request, "k")).reason == "unavailable"  # during the cooldown
    refresh = await cache.lookup(request, "k", CacheRules(no_cache=True))
    assert (refresh.status, refresh.reason) == ("BYPASS", "unavailable")  # no store attempt either


# ---------- headers ----------
def test_status_and_reason_headers():
    response = Response()
    apply_cache_headers(response, CacheLookup("BYPASS", reason="no_temperature"))
    assert response.headers["x-gateway-cache"] == "BYPASS"
    assert response.headers["x-gateway-cache-reason"] == "no_temperature"
    other = Response()
    apply_cache_headers(other, CacheLookup("MISS", "k"))
    assert other.headers["x-gateway-cache"] == "MISS"
    assert "x-gateway-cache-reason" not in other.headers


def hit_headers(entry):
    recorder = RecordingLogger()
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(usage_logger=recorder)))
    ctx = UsageContext(key_id="k", requested_model="m", started=time.monotonic())
    response = Response()
    serve_cache_hit(request, response, ctx, entry)
    return response.headers


def entry_with(ttl, age=12):
    return CachedEntry(
        key="a" * 64, response=resp(), provider="gemini", model="gem-x",
        usage_source="provider", age_seconds=age, ttl=ttl,
    )


def test_a_hit_reports_the_remaining_ttl_when_it_is_known():
    assert hit_headers(entry_with(ttl=60))["x-gateway-cache-ttl"] == "48"
    assert hit_headers(entry_with(ttl=10, age=12))["x-gateway-cache-ttl"] == "0"  # never negative
    assert "x-gateway-cache-ttl" not in hit_headers(entry_with(ttl=None))


@pytest.mark.asyncio
async def test_store_after_miss_reports_the_ttl_only_when_it_stored():
    request = req("hi", temperature=0.0)
    rules = CacheRules(ttl=120)
    cache = make_cache()
    lookup = await cache.lookup(request, "k1", rules)
    response = Response()
    assert await store_after_miss(cache, lookup, rules, response, resp(), "p", "m", "provider") is True
    assert response.headers["x-gateway-cache-ttl"] == "120"

    for nothing in (None, CacheLookup("BYPASS", reason="no_store")):  # nothing to store
        response = Response()
        assert await store_after_miss(cache, nothing, rules, response, resp(), "p", "m", "provider") is False
        assert "x-gateway-cache-ttl" not in response.headers

    other = await cache.lookup(req("other", temperature=0.0), "k1", rules)  # an answer that must not be stored
    response = Response()
    assert await store_after_miss(cache, other, rules, response, resp(finish="length"), "p", "m", "provider") is False
    assert "x-gateway-cache-ttl" not in response.headers

    redis = FakeRedis()  # a broken Redis
    broken = make_cache(redis)
    lookup = await broken.lookup(request, "k1")
    redis.error = RuntimeError("boom")
    response = Response()
    assert await store_after_miss(broken, lookup, None, response, resp(), "p", "m", "provider") is False
    assert "x-gateway-cache-ttl" not in response.headers


# ---------- purge ----------
@pytest.mark.asyncio
async def test_purge_deletes_only_cache_entries_in_batches():
    redis = FakeRedis()
    cache = make_cache(redis)
    for i in range(1200):
        redis.data[f"{KEY_PREFIX}{i:064x}"] = b"x"
    redis.data["cb:gemini"] = b"breaker state"
    redis.data["rl:key-1"] = b"limiter state"

    assert await cache.purge() == 1200
    assert sorted(redis.data) == ["cb:gemini", "rl:key-1"]  # other features' keys are untouched
    assert redis.deleted_batches == [500, 500, 200]
    assert cache.stats()["purged"] == 1200
    assert (await cache.lookup(req("hi", temperature=0.0), "k1")).status == "MISS"


@pytest.mark.asyncio
async def test_purging_an_empty_cache_is_fine():
    assert await make_cache().purge() == 0


@pytest.mark.asyncio
async def test_purge_reports_redis_errors_instead_of_hiding_them():
    redis = FakeRedis()
    redis.error = ConnectionError("down")
    cache = make_cache(redis)
    with pytest.raises(ConnectionError):
        await cache.purge()
    redis.error = None
    assert (await cache.lookup(req("hi", temperature=0.0), "k1")).status == "MISS"  # no cooldown was started